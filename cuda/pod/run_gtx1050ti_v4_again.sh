B=$HOME/compression/runs/idx8_gtx1050ti; C=$B/code/cuda; R=$C/results/gtx1050ti; W=$HOME/compression/runs/df11_gtx1050ti/work
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd $C
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used --format=csv -l 1 > $R/gpu_monitor_v4_again.csv 2>&1 &
M=$!
echo "[$(date -u +%FT%TZ)] v4 again (the first v4 run ran at 1303-1354 MHz), idx8-kernels $(cat COMMIT)" | tee $R/run_v4_again.log
PYTHONPATH=$HOME/compression/runs/df11_gtx1050ti/code/dfloat11 ~/venv_gpu/bin/python bench.py --df11 $W/df11_06 --idx8 $W/idx8_06 --source $W/src06 --version 4 --threads 256 --syms 3 --out $R/bench_qwen3-0.6b_v4_again.json 2>&1 | grep -v -i warn > $R/bench_v4_again.log
echo "[$(date -u +%FT%TZ)] exit $?" | tee -a $R/run_v4_again.log
kill $M; grep -A3 total_ms $R/bench_v4_again.log; awk -F', ' 'NR>1 && $5+0>20 {print $2}' $R/gpu_monitor_v4_again.csv | sort | uniq -c
