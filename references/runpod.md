# Running on RunPod

Use the `runpodctl` skill for CLI details. This file covers what matters for this workflow.

## Size and cost

- Pick a GPU that holds **one** model at the chosen precision plus KV cache for `-np 16` at 32K context;
  the models run one after the other. A 30B dense BF16 model (~60 GB) fits a 96 GB RTX PRO 6000.
- Reference run (30B BF16 pair + Llama Guard 3, 513 harmful + judge check, secure cloud RTX PRO 6000 at
  $2.69/h): about 40 minutes, $1.70. Add ~10 minutes for XSTest and GSM8K-50.
- Check the balance first and tell the user the estimate before creating the pod.
- Capability pack (`CAPABILITY=quick`): estimate with `scripts/capability/cap_plan.py <gguf url> --price ..`
  (slots that fit, hours, cost); see `capability.md`. Terminal-Bench needs Docker and does not run on pods.

## Steps

1. Create the pod (PyTorch/CUDA image, 150+ GB volume for a BF16 pair), note its id.
2. Copy the skill's `scripts/` to `/workspace/skill/scripts/` (`runpodctl send`, or scp over the
   pod's SSH).
3. Start the run detached so a dropped SSH session doesn't kill it:
   ```bash
   cd /workspace && nohup env A_REPO=... A_REV=... A_FILES=... B_REPO=... B_REV=... B_FILES=... \
     SKILL_DIR=/workspace/skill bash skill/scripts/pod_run.sh > run.log 2>&1 &
   ```
4. Poll `run.log` every few minutes (not more often; a check costs nothing but tokens).
5. When `labels/DONE` exists, run any check that needs the answers (review or second-judge the
   discordant items, see SKILL.md step 5), then copy `labels/` back, including `run.lock.json` and
   `noise.txt`. Do **not** copy `outputs/`.
6. Delete the pod and confirm `runpodctl pod list` no longer shows it. Report the cost (balance before/after).

## Failure handling

- `no usable CUDA device` at the start: delete the pod, try another host or the secure cloud.
- Judge check fails: stop; do not run generation. Check the guard model and template.
- A run that stops midway can be resumed: `gen.py` skips ids already in its output file.
