NES benefits from a large batch size, but naive implementations require large amounts of memory. Therefore any strategy that reduces memory without crippling computational efficiency is valuable.

## Optimization #0: Batch operations
Instead of creating a copy of the neural network for each member of the population, it's more efficient to simply use batch matrix multiplication/batch convolution. This allows us to use GPUs instead of CPU clusters. The savings are obviously hardware-dependent.

## Optimization #1: Storing noise tensors instead of perturbed weights
For a linear function, (m+e,x) = (m,x)+(e,x), so we can calculate the perturbed output from the noise tensor and the mean weight tensor. The extra operations are relatively inexpensive, since addition is cheap and (m,x) is not a batch operation. The direct benefit is that it allows a 50% memory saving when doing antithetic sampling. In fact, since the batch dimension is halved, there is a speedup over using perturbed weights. The indirect benefit is that it allows the following optimization.

## Optimization #2: Efficient Noise Sampling
Batch matrix multiplication is still rather slow, and the noise tensors still take up large amounts of memory. In the original implementation, an independent Gaussian is sampled for each parameter for each member. Several strategies can be used to reduce the cost with hopefully minor or no increase in variance.
### Reusing noise
The general idea is to reuse noise elements between members, but to shuffle them somehow. A rough justification for doing this is that any small subset of parameters in the population will have low correlation to each other, and parameters in the same member are uncorrelated.

One approach is to use a single noise matrix for each layer. For each member, we fix random permutations for the layer input and/or output. This is equivalent to permuting the rows/columns of the noise matrix. For a layer of input length M and output length N, and for a given weight, the probability that two members select the same value is 1/M, 1/N, and 1/(M*N) when permuting inputs, outputs, or both, respectively. Memory usage is reduced from O(population size * input length * output length) to O(population size * (input length + output length)); practically speaking, it is a non-issue. The computational cost for (e,x) is now the cost of a single non-batch matrix multiplication plus the permutation(s); the total overhead is about 1.5x the cost of calculating (m,x).

### Bernoulli noise (not implemented)
The noise distribution is restricted to +/- c with probability 0.5 for each element, which still yields 2^n search directions. This allows the noise tensors to be Boolean, reducing the memory cost by a factor of 16 versus half-precision. In addition, using a conditional reduction in place of batch matrix multiplication should be faster.

### Sparse noise
For each member's noise matrix, each row has k non-zero entries, for some small, fixed constant k. In other words, an output only receives noise from k inputs. The memory usage is then O(population size * output length * k). Instead of using batch matrix multiplication we can do k selections + additions, leading to a reduced computational cost. A test implementation shows this is not much faster than the permutation approach.


The strategies can also be combined, though there are diminishing returns to doing so. For example, for the permutation approach, only a subset of inputs/outputs can be selected.
