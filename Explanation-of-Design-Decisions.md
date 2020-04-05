NES benefits from a large batch size, but naive implementations require large amounts of memory. Therefore any strategy that reduces memory without crippling computational efficiency is valuable.

Optimization #0: Batch operations:
Instead of creating a copy of the neural network for each member of the population, it's more efficient to simply use batch matrix multiplication/batch convolution. This allows us to use GPUs instead of CPU clusters.

Optimization #1: Storing noise tensors instead of perturbed weights:
For a linear function, (m+e,x) = (m,x)+(e,x), so we can calculate the perturbed output from the noise tensor and the mean weight tensor. The extra operations are relatively inexpensive, since addition is cheap and (m,x) is not a batch operation. The primary benefit is that it allows a 50% memory saving when sampling positive/negative noise pairs. In fact, since the batch dimension is halved, there is a speedup over using perturbed weights. The secondary benefit is that it allows the following two optimizations.

Optimization #2: Reusing noise:
Any scheme that reuses noise values will introduce some sort of correlation between samples or in the sample direction, increasing the variance of the sample update.

My proposed strategy is to create a large noise tensor and shift the batch index by 1 for each layer. In other words, layer 1 uses noise vector i for batch element i, layer 2 uses noise vector i+1 for batch element i, and so on. The distribution for each noise vector will be unchanged, and the correlation shouldn't lead to any practical ill-effects. The benefit is that the memory cost is reduced from O(population size * layer count) to O(population size + layer count). Memory usage would be further reduced by using torch.as_strided, so that each layer reuses noise between batches, but unfortunately it seems that currently torch.bmm doesn't play well with overlapped tensors.

Optimization #3: Boolean noise tensors (not implemented):
The noise distribution is restricted to +/- c with probability 0.5 for each element, which still yields 2^n search directions. This reduces the memory cost by a factor of 16 versus half-precision. In addition, a sufficiently optimized operation should be faster to compute.