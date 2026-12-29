def attention_backward(grad_O, cache):
    """
    grad_O: ∂L/∂O, supplied by the layers after attention.
            Shape: (..., Nq, Dv)

    cache: (Q, K, V, P, scale), saved during the forward pass.
           scale = 1 / sqrt(d_k)

    Returns:
        grad_Q: ∂L/∂Q, same shape as Q
        grad_K: ∂L/∂K, same shape as K
        grad_V: ∂L/∂V, same shape as V
    """
    Q, K, V, P, scale = cache

    # 1. Hold P fixed:
    #    dO = P dV
    #    ∂L/∂V = Pᵀ (∂L/∂O)
    grad_V = P.swapaxes(-1, -2) @ grad_O

    # 2. Hold V fixed:
    #    dO = (dP) V
    #    ∂L/∂P = (∂L/∂O) Vᵀ
    grad_P = grad_O @ V.swapaxes(-1, -2)

    # 3. Apply the row-wise softmax backward formula:
    #    ∂L/∂S = P ⊙ [∂L/∂P - rowsum(P ⊙ ∂L/∂P)]
    row_sum = (P * grad_P).sum(axis=-1, keepdims=True)
    grad_S = P * (grad_P - row_sum)

    # 4. Hold K fixed:
    #    dS = scale * (dQ) Kᵀ
    #    ∂L/∂Q = scale * (∂L/∂S) K
    grad_Q = scale * (grad_S @ K)

    # 5. Hold Q fixed:
    #    dS = scale * Q (dK)ᵀ
    #    ∂L/∂K = scale * (∂L/∂S)ᵀ Q
    grad_K = scale * (grad_S.swapaxes(-1, -2) @ Q)

    return grad_Q, grad_K, grad_V