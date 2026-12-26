import pytest
import torch

from oxydrop_ml import losses


@pytest.mark.parametrize('head', ['spo2', 'low'])
def test_infinite_label_has_no_effect_on_loss_or_gradients(head):
    pred = torch.tensor([94., 94.] if head == 'spo2' else [-2., -2.], requires_grad=True)
    logvar = torch.zeros(2, requires_grad=True)
    y = torch.tensor([95. if head == 'spo2' else 1., float('inf')])

    def evaluate(n):
        args = y[:n], torch.ones(n, dtype=torch.bool), torch.ones(n)
        if head == 'spo2':
            return losses.spo2_loss(pred[:n], logvar[:n], *args)
        return losses.low_loss(pred[:n], *args, pos_weight=2., focal=2.)

    inputs = (pred, logvar) if head == 'spo2' else (pred,)
    single, batch = evaluate(1), evaluate(2)
    torch.testing.assert_close(batch, single)
    torch.testing.assert_close(torch.autograd.grad(batch, inputs), torch.autograd.grad(single, inputs))
