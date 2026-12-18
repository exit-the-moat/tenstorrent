#!/bin/bash
# img21 counted queues: 5 prompts x 4 seeds (offsets 0..3) after a warm-up per prompt, two starts for the LoFi config, one for HiFi2
cd /opt/ep3/qi21
F="mm=minimal swiglu_fused=1 act8=1 fuse_qk=1 qkv_split=1 att8=1 kv8=1 ln_fused=1 mm_tuned=1"
./job.sh qL1 3600 python -u model/gen.py qL1 all --seeds 0,1,2,3 --queue $F mm_fid=LoFi > /dev/null; grep -E "RESULT|CLOCK|JOB_" logs/qL1.log | cut -c1-120
./job.sh qL2 3600 python -u model/gen.py qL2 all --seeds 0,1,2,3 --queue $F mm_fid=LoFi > /dev/null; grep -E "RESULT|CLOCK|JOB_" logs/qL2.log | cut -c1-120
./job.sh qH1 3600 python -u model/gen.py qH1 all --seeds 0,1,2,3 --queue $F > /dev/null; grep -E "RESULT|CLOCK|JOB_" logs/qH1.log | cut -c1-120
echo QUEUES_DONE
