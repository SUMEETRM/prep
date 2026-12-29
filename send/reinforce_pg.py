import torch

def reinforce_update(policy, states, actions, returns, alpha):
    """
    One episode sampled from the current policy:
        states:  float tensor [T, state_dim]
        actions: long tensor  [T]
        returns: float tensor [T], containing G_t

    policy outputs logits, without a softmax.
    """
    params = tuple(p for p in policy.parameters() if p.requires_grad)
    total_gradient = [torch.zeros_like(p) for p in params]
    for t in range(len(actions)):
        a = actions[t].item()
        G_t = returns[t].detach()
        # z_b(s_t; theta), for every action b.
        logits = policy(states[t].detach().unsqueeze(0)).squeeze(0)
        num_actions = logits.numel()

        probs = torch.softmax(logits.detach(), dim = 0)

        # Differentiate EACH logit through the policy network.
        # grad_z[b][j] = derivative of logit z_b w.r.t. parameter tensor j.
        grad_z = []
        for b in range(num_actions):
            # This code differentiates each network output with respect to the network’s parameters. There is no target or loss in this step.
            derivatives = torch.autograd.grad(
                outputs=logits[b],
                inputs=params,
                retain_graph=(b < num_actions - 1),
            )
            grad_z.append(derivatives)

            # Assemble your formula for each parameter tensor.
        for j in range(len(params)):
            # (1 - pi(a | s_t)) * grad_theta z_a
            grad_log_prob = (1-probs[a]) * grad_z[a][j]
            # Subtract sum_{b != a} pi(b | s_t) * grad_theta z_b
            for b in range(num_actions):
                if b!=a:
                    grad_log_prob = (grad_log_prob - probs[b] * grad_z[b][j])
            total_gradient[j] += G_t * grad_log_prob

    # theta <- theta + alpha * total_gradient
    with torch.no_grad():
        for parameter, gradient in zip(params, total_gradient):
            parameter.add_(alpha * gradient)