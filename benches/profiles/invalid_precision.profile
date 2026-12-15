# Invalid fixture: int3 is not a supported precision.
version = 1

[case]
name = invalid-precision-gemm
dim = 8
precision = int3
kind = gemm
m = 16
n = 16
k = 16
seed = 0x2002
