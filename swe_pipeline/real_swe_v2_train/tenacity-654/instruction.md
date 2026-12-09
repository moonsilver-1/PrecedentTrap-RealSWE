Avoid computing huge arbitrary-precision powers (`exp_base ** exponent`) in `wait_exponential.__call__` when the result already exceeds `max`, using a logarithmic bound check first.
