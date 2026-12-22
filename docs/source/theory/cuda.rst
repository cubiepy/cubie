CUDA and GPU Computing
======================

Cubie runs on NVIDIA GPUs through the CUDA programming model. Here you
will find why GPUs fit batch ODE solving and where the main performance
limits lie.

What is a GPU?
--------------

A Graphics Processing Unit (GPU) packs thousands of small processors
that execute the same instruction across many inputs at once. On a
modern NVIDIA GPU, those *CUDA cores* sit in *Streaming
Multiprocessors* (SMs). Each SM has a small pool of fast on-chip
*shared memory* (typically 48--100 KB) and access to several gigabytes
of slower *global memory* (VRAM).

What is CUDA?
-------------

CUDA is NVIDIA's programming model for running general-purpose
numerical code on NVIDIA GPUs. When you run a solve, cubie launches a
GPU program (a *kernel*) across a grid of *threads* grouped into
*blocks*. Threads in the same block share an SM's shared memory and
can synchronise with each other.

Cubie uses `Numba <https://numba.pydata.org/>`__ to compile your Python
equations and solver settings into CUDA kernels on the fly, so you
never write CUDA or C++ yourself.

Why Batch ODE Solving Maps to CUDA
----------------------------------

Each initial value problem in your batch is independent, with its own
states, parameters and time-stepping loop. Cubie assigns one CUDA
thread to each trajectory. Because trajectories do not depend on one
another, the GPU integrates thousands of them at once.

A single trajectory runs roughly 10 times slower on one GPU thread than
on a modern CPU core. Adding more threads is nearly free, though, so a
few dozen trajectories already break even. At the batch sizes cubie
targets (thousands to hundreds of thousands of runs), the GPU is orders
of magnitude faster than running those solves one by one on a CPU.

Memory Hierarchy and Bottlenecks
--------------------------------

The main limit in GPU ODE solving is *memory bandwidth*. When tens of
thousands of threads write saved states to VRAM at once, you saturate
the memory bus between the SMs and VRAM.

Cubie cuts down memory traffic in four ways:

**Fixed parameters.**
   When a parameter holds one value across your batch, cubie compiles
   that number directly into the GPU code instead of reading it from
   memory during every step.

**Compact Jacobians.**
   Storing a dense :math:`n \times n` Jacobian per trajectory would use
   too much memory on the GPU. For iterative linear solvers, cubie
   generates a symbolic Jacobian--vector product so you store only a
   few vectors per trajectory. For direct solves, cubie builds a sparse
   LU factorisation tailored to the non-zero entries of your equations
   (see :doc:`jacobians` and :doc:`solvers`).

**Selective saving.**
   Cubie writes only the states and observables you request back to
   VRAM, and keeps intermediate states in fast on-chip memory.

**On-GPU summaries.**
   When you request summary metrics (mean, max, peaks and so on), cubie
   accumulates them on the GPU while integrating, so you never have to
   write full trajectories to VRAM.

Shared Memory and Occupancy
---------------------------

Each SM has a fixed pool of shared memory. Cubie stores per-thread
working arrays in either local memory (registers and thread-local
storage) or shared memory. When each thread uses more shared memory or
more registers, fewer threads can stay resident on an SM at once, which
lowers *occupancy*.

By default (``auto_performance=True``), cubie chooses buffer locations,
loop unrolling and launch block size for your system and GPU. You can
benchmark alternative choices on your own batch with
:meth:`~cubie.batchsolving.solver.Solver.optimize`, or override any
buffer's placement directly with its ``*_location`` setting (see
:doc:`/user_guide/using_the_solver/configuration`). To see how much
time cubie spends compiling, transferring data and running the GPU
kernel, set ``time_logging_level`` or inspect
:class:`~cubie.time_logger.TimeLogger`.
