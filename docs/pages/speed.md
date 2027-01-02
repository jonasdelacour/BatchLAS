# Speed {#speed_charts}

Each pair of bars is one size: thousands of small matrices, or a hundred or so large ones, in one call. **Higher is faster.**
The number on top says how many times as fast as NVIDIA BatchLAS is. Point at a pair to see the times.

\htmlinclude speed_charts.html

## How it was measured

On an RTX 4090 in single precision (the Hermitian functions in complex single precision), all matrices square, equations with one
right-hand side. The scale is Gflop/s, billions of calculations per second, counted the same way for both. Times are medians of
8 calls, after BatchLAS has settled on its kernel. Where NVIDIA's library is faster, BatchLAS normally calls it, so the two bars
come out equal.

\htmlinclude speed_table.html

To redraw the charts after a speed-up, see @ref the-performance-check.
