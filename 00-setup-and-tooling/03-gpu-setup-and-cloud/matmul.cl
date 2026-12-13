// One work-item per output cell. Inputs are row-major FP32 square matrices.
__kernel void matmul(__global const float *a, __global const float *b,
                     __global float *c, const int n) {
    const int col = get_global_id(0);
    const int row = get_global_id(1);
    float total = 0.0f;
    for (int k = 0; k < n; ++k) {
        total += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = total;
}
