# Step 0 notes: math -> picture -> Rust

One section per concept. Line numbers are as of the commit that added the section.

## Concept: CPU references, cpu::add and cpu::add_bias

File: steps/00-toolchain/src/lib.rs

### cpu::add (lines 11-16)

    Math:  out[i, j] = a[i, j] + b[i, j]  for every index, shape(a) = shape(b)

    Part 1: same shape or stop                       line 12
        a: [2, 3]   b: [2, 3]    ok
        a: [2, 3]   b: [3, 2]    panic "add: shape mismatch"
      assert_eq!(a.shape(), b.shape(), ...)

    Part 2: get both into row-major storage order    line 14
        m = 1 2 3        storage: [1 2 3 4 5 6]    strides [3, 1]
            4 5 6
        m.t() = 1 4      same storage [1 2 3 4 5 6], strides [1, 3]
                2 5      reading storage in order gives 1 2 3 4 5 6
                3 6      but the logical row-major order is 1 4 2 5 3 6
      let (a, b) = (a.clone().contiguous(), b.clone().contiguous());
      contiguous() rewrites storage to [1 4 2 5 3 6], so position k in data()
      is the same logical element in both tensors.

    Part 3: add position by position                 line 15
        a.data()  [1  2  3  4]
                   +  +  +  +
        b.data()  [10 20 30 40]
                   =  =  =  =
        out       [11 22 33 44]
      a.data().iter().zip(b.data())  pairs them: (1,10) (2,20) ...
      .map(|(x, y)| x + y)           adds each pair
      .collect()                     builds a Vec<f32>

    Part 4: wrap with a's shape                      line 16
      Tensor::from_vec(data, a.shape()).unwrap()
      unwrap can't fail: data.len() == numel by construction.

### cpu::add_bias (lines 20-30)

    Math:  out[r, c] = x[r, c] + bias[c]
           broadcasting: bias acts like a [rows, cols] tensor with stride 0 on rows

    Part 1: shape checks                             lines 21-23
        x: [rows, cols] = [2, 3]    bias: [cols] = [3]
      assert x is 2-D, take (rows, cols), assert bias.shape() == [cols]

    Part 2: the broadcast, drawn
        x =  1  2  3      bias = [10 20 30] repeated on every row:
             4  5  6               10 20 30
                                   10 20 30
        out = 11 22 33
              14 25 36
      r never touches bias: that is "stride 0 on rows".

    Part 3: the double loop                          lines 25-27
        for r in 0..rows        r = 0 ............ r = 1
          for c in 0..cols      c = 0, 1, 2        c = 0, 1, 2
            push x[r,c] + bias[c]
        push order: (0,0) (0,1) (0,2) (1,0) (1,1) (1,2)  = row-major
      x.get(&[r, c]) goes through offset(), so a transposed x still works.

    Part 4: wrap                                     line 30
      Tensor::from_vec(data, x.shape()).unwrap()

## Concept: host <-> device, Gpu and GpuTensor

File: crates/tensor/src/gpu.rs

    The picture: two separate memories joined by a slow bus

        HOST (CPU, RAM)                         DEVICE (GPU, 12 GB GDDR6)
        +-------------------+    PCIe bus       +-------------------+
        | Tensor            |  clone_htod --->  | GpuTensor         |
        |  data  Vec<f32>   |                   |  buf CudaSlice<f32>|
        |  shape, strides   |  <--- clone_dtoh  |  shape            |
        +-------------------+                   +-------------------+
                                                 work queue = stream:
                                                 [copy][kernel][copy] -> runs in order

    Math: nothing new. A GpuTensor is always contiguous, so element (i0..ik)
    sits at  sum_k i_k * rowmajor_stride[k]  and it needs no strides field.

### Gpu (lines 13-33)

    Part 1: the fields                               line 13
        ctx:    Arc<CudaContext>   "I own GPU 0" (the device, its memory)
        stream: Arc<CudaStream>    the in-order queue all our work goes into
      Arc = shared ownership; Arc::clone bumps a refcount, it doesn't copy the GPU.

    Part 2: opening the device                       lines 21-22
        CudaContext::new(0)?      device ordinal 0; ? returns Err early if
                                  there's no driver or no GPU
        ctx.default_stream()      the stream every launch and copy goes on

    Part 3: ctx() / stream() return &Arc<...>, a borrow, so callers can
            launch on the stream without taking it from Gpu.

### GpuTensor (lines 36-71)

    Part 1: the fields                               line 36
        buf:   CudaSlice<f32>   a pointer + length in device memory
        shape: Vec<usize>       host-side bookkeeping only; the GPU never sees it

    Part 2: zeros                                    line 44
        shape [7, 5]  ->  numel = 7*5 = 35  ->  alloc_zeros::<f32>(35)
        device: [0 0 0 ... 0]  (35 floats)

    Part 3: buf() vs buf_mut()                       lines 57, 62
        &CudaSlice   -> kernel input  (const float* a)
        &mut CudaSlice -> kernel output (float* out): one writer at a time,
                          the borrow checker enforces it

    Part 4: to_cpu (device -> host)                  lines 68-69
        device buf [11 22 33 44 55 66]
              | clone_dtoh: waits for earlier stream work, then copies
              v
        host Vec  [11 22 33 44 55 66]  + shape [2, 3]  -> Tensor::from_vec
      from_vec can't fail here, hence expect().

### Tensor::to_gpu (host -> device, lines 76-78)

    Part 1: make it row-major first                  line 76
        m.t(): storage [1 2 3 4 5 6], strides [1, 3]   (a view)
        contiguous():  storage [1 4 2 5 3 6]           (logical order)
      The GPU buffer has no strides, so the bytes must already be in logical order.

    Part 2: copy across                              line 77
        clone_htod(host.data())   host [1 4 2 5 3 6]  --PCIe-->  device [1 4 2 5 3 6]

    Part 3: keep the shape                           line 78
        GpuTensor { buf, shape: [3, 2] }
