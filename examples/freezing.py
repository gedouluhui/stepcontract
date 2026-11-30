"""Declare an intentionally frozen layer and train the remaining parameters."""
import json

import torch

from stepcontract import StepContract


def main():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2),
        torch.nn.Tanh(),
        torch.nn.Linear(2, 1),
    )
    model[0].requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    audit = StepContract(
        model,
        optimizer,
        required_parameters=['2.weight', '2.bias'],
    )
    frozen_before = model[0].weight.detach().clone()
    trainable_before = model[2].weight.detach().clone()

    audit.run_step(model(torch.tensor([[1.0, -2.0], [0.5, 3.0]])).sum())

    report = audit.report()
    assert report['status'] == 'PASS', report['findings']
    assert torch.equal(model[0].weight, frozen_before)
    assert not torch.equal(model[2].weight, trainable_before)
    assert [event['kind'] for event in report['events']] == ['zero_grad', 'backward', 'step']
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
