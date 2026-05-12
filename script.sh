sudo ${ncu} --nvtx --call-stack --set full --import-source yes --source-folders . -f --export gemm_divide.ncu-rep ./a.out
# 生成ncu报告

nvcc -lineinfo -lcublas reduce.cu && ./a.out