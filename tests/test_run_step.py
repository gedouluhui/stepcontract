"""The convenience step must preserve the explicit wrapper contract."""
import copy
from unittest.mock import patch

import pytest
import torch

from stepcontract import StepContract


def stochastic_model():
    return torch.nn.Sequential(
        torch.nn.Linear(2, 3),
        torch.nn.Dropout(0.25),
        torch.nn.Linear(3, 1),
    )


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=False):
            assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def assert_same_training_state(left_model, left_optimizer, right_model, right_optimizer):
    for left, right in zip(left_model.parameters(), right_model.parameters(), strict=False):
        assert torch.equal(left, right)
        if left.grad is None or right.grad is None:
            assert left.grad is right.grad
        else:
            assert torch.equal(left.grad, right.grad)
    assert_nested_equal(left_optimizer.state_dict(), right_optimizer.state_dict())


@pytest.mark.parametrize('optimizer_type', [torch.optim.SGD, torch.optim.AdamW])
def test_run_step_matches_explicit_wrappers_exactly_and_preserves_rng(optimizer_type):
    model = stochastic_model()
    control = copy.deepcopy(model)
    optimizer = optimizer_type(model.parameters(), lr=0.01)
    control_optimizer = optimizer_type(control.parameters(), lr=0.01)
    required = [name for name, _ in model.named_parameters()]
    audit = StepContract(model, optimizer, required_parameters=required)
    explicit = StepContract(control, control_optimizer, required_parameters=required)
    inputs = torch.tensor([[1.0, -2.0], [0.5, 3.0]])

    torch.manual_seed(17)
    explicit_loss = control(inputs).sum()
    explicit_rng = torch.get_rng_state().clone()
    explicit.zero_grad()
    explicit.backward(explicit_loss)
    explicit.step()
    explicit_rng_after = torch.get_rng_state().clone()

    torch.manual_seed(17)
    convenience_loss = model(inputs).sum()
    convenience_rng = torch.get_rng_state().clone()
    audit.run_step(convenience_loss)
    convenience_rng_after = torch.get_rng_state().clone()

    assert torch.equal(explicit_rng, convenience_rng)
    assert torch.equal(explicit_rng_after, convenience_rng_after)
    assert_same_training_state(model, optimizer, control, control_optimizer)
    assert audit.report() == explicit.report()
    assert [event['kind'] for event in audit.report()['events']] == ['zero_grad', 'backward', 'step']
    assert audit.report()['status'] == 'PASS'


def test_run_step_without_zero_grad_matches_explicit_residual_gradient_path():
    model = torch.nn.Linear(2, 1, bias=False)
    control = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    control_optimizer = torch.optim.SGD(control.parameters(), lr=0.1)
    audit = StepContract(model, optimizer, required_parameters=['weight'])
    explicit = StepContract(control, control_optimizer, required_parameters=['weight'])
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.25)
    for parameter in control.parameters():
        parameter.grad = torch.full_like(parameter, 0.25)
    inputs = torch.tensor([[1.0, 2.0]])

    explicit.backward(control(inputs).sum())
    explicit.step()
    audit.run_step(model(inputs).sum(), zero_grad=False)

    assert_same_training_state(model, optimizer, control, control_optimizer)
    assert audit.report() == explicit.report()
    assert [event['kind'] for event in audit.report()['events']] == ['backward', 'step']
    assert audit.report()['status'] == 'FAIL'
    assert 'residual_gradient' in {finding['rule'] for finding in audit.report()['findings']}


def test_run_step_can_finish_an_explicitly_accumulated_window():
    model = torch.nn.Linear(2, 1, bias=False)
    control = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    control_optimizer = torch.optim.SGD(control.parameters(), lr=0.1)
    audit = StepContract(model, optimizer, required_parameters=['weight'], accumulation_steps=2)
    explicit = StepContract(control, control_optimizer, required_parameters=['weight'], accumulation_steps=2)
    first = torch.tensor([[1.0, 2.0]])
    second = torch.tensor([[3.0, -1.0]])

    audit.zero_grad()
    audit.backward(model(first).sum() / 2)
    audit.run_step(model(second).sum() / 2, zero_grad=False)

    explicit.zero_grad()
    explicit.backward(control(first).sum() / 2)
    explicit.backward(control(second).sum() / 2)
    explicit.step()

    assert_same_training_state(model, optimizer, control, control_optimizer)
    assert audit.report() == explicit.report()
    assert [event['kind'] for event in audit.report()['events']] == ['zero_grad', 'backward', 'backward', 'step']
    assert audit.report()['status'] == 'PASS'


def test_run_step_does_not_hide_the_declared_accumulation_count():
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    audit = StepContract(model, optimizer, required_parameters=['weight'], accumulation_steps=2)

    audit.run_step(model(torch.ones(1, 2)).sum())

    report = audit.report()
    assert report['status'] == 'FAIL'
    assert 'accumulation_count' in {finding['rule'] for finding in report['findings']}
    assert report['summary']['completed_steps'] == 1


def test_run_step_returns_the_wrapped_step_result():
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    audit = StepContract(model, optimizer, required_parameters=['weight'])
    marker = object()

    with patch.object(optimizer, 'step', return_value=marker):
        result = audit.run_step(model(torch.ones(1, 2)).sum())

    assert result is marker


def test_run_step_failure_is_sticky_error_after_a_successful_retry():
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    audit = StepContract(model, optimizer, required_parameters=['weight'])

    with pytest.raises(AttributeError):
        audit.run_step(1.0)
    failed = audit.report()
    assert failed['status'] == 'ERROR'
    assert [event['kind'] for event in failed['events']] == ['zero_grad', 'backward']
    assert failed['events'][-1]['outcome'] == 'failed'

    audit.run_step(model(torch.ones(1, 2)).sum())
    retried = audit.report()
    assert retried['status'] == 'ERROR'
    assert retried['summary']['completed_steps'] == 1
    assert retried['events'][-1]['outcome'] == 'completed'
    error = next(finding for finding in retried['findings'] if finding['rule'] == 'execution_error')
    assert error['event_index'] == 1


def test_run_step_rejects_non_boolean_zero_grad_before_an_event():
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    audit = StepContract(model, optimizer, required_parameters=['weight'])
    before = audit.report()

    with pytest.raises(ValueError, match='zero_grad must be boolean'):
        audit.run_step(model(torch.ones(1, 2)).sum(), zero_grad=1)

    assert audit.report() == before
