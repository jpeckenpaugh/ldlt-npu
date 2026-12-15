# Invalid fixture: dim 12 is not a supported array edge length.
version = 1

[case]
name = invalid-dim-gemm
dim = 12
precision = int8
kind = gemm
m = 16
n = 16
k = 16
seed = 0x2001
