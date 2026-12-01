"""Accumulate two explicitly scaled microbatches before one optimizer step."""
import copy
import json

import torch

from stepcontract import StepContract


def main():
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1, bias=False)
    control = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    control_optimizer = torch.optim.SGD(control.parameters(), lr=0.1)
    audit = StepContract(
        model,
        optimizer,
        required_parameters=['weight'],
        accumulation_steps=2,
    )
    first = torch.tensor([[1.0, 2.0]])
    second = torch.tensor([[3.0, -1.0]])

    audit.zero_grad()
    audit.backward(model(first).sum() / 2)
    audit.run_step(model(second).sum() / 2, zero_grad=False)

    control_optimizer.zero_grad()
    (control(first).sum() / 2).backward()
    (control(second).sum() / 2).backward()
    control_optimizer.step()

    report = audit.report()
    assert report['status'] == 'PASS', report['findings']
    assert torch.equal(model.weight, control.weight)
    assert torch.equal(model.weight.grad, control.weight.grad)
    assert [event['kind'] for event in report['events']] == ['zero_grad', 'backward', 'backward', 'step']
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
