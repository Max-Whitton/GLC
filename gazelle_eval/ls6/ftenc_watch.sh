#!/bin/bash
# LS6 login node: wait for the ftenc epoch-15 checkpoint on /work2 (copied from Stampede3 scratch by runs/glc_paths_3sets/ftenc_ckpt_copy.sh), then
# start the dev-chain submitter (ftenc paths) and the LS6 scoring loop (score3, development queue).
CK=/work2/11913/maxwh/stampede3/runs/glc_vjepa21_8x8_fix_ftenc/checkpoints/checkpoint_epoch_00015.pyth
H=/work2/11913/maxwh/ls6/handoff; R=/work2/11913/maxwh/stampede3/runs/glc_paths_3sets
echo "ftenc_watch start $(date)"
until [ -s $CK ] && [ $(( $(date +%s) - $(stat -c %Y $CK) )) -gt 120 ]; do sleep 120; done   # present and not still growing
echo "checkpoint found $(date): $(ls -la $CK)"
cd $H && nohup setsid bash submit_pending.sh --loop >> logs/submit_pending_3sets.log 2>&1 < /dev/null &
cd $R && P=development T=02:00:00 nohup setsid bash score3_submit.sh --loop >> logs/score3_submit_ls6.log 2>&1 < /dev/null &
echo "loops started $(date)"
