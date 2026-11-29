# Live automation deploy log

## 2026-11-29: runner image rebuilt from main, live jobs updated (Leo)

**Context.** `MS4--CI-&-Live` was merged to `main` through a pull request. It contains the CI lint and build jobs, the race-day automation, and the API fix that makes the Live endpoints answer 503 instead of 500 when a live file can't be read. GitHub Actions was green before the merge.

`REBUILD=1 bash deploy/live_automation_setup.sh apply` stopped at step 3 with `PERMISSION_DENIED` (`cloudtasks.queues.getIamPolicy`), because Leo's account has Editor and Cloud Run Admin, not IAM Admin. Nothing was changed by that run. Step 3's permissions had already been set up by the project owner, so only the rebuild and job updates were done, by hand.

**What was run (from the repo root, on `main` after the merge):**

1. Build the runner image:
   ```
   gcloud builds submit --project ac215-f1whylap --config cloudbuild.retrain.yaml \
     --ignore-file .gcloudignore.retrain \
     --substitutions=_TAG=live-auto,_COMMIT=$(git rev-parse HEAD) .
   ```
   Result: SUCCESS. Cloud Build ID `60eec123-8c6a-4088-99c2-85ed65ddb668`.

2. New image:
   `us-east1-docker.pkg.dev/ac215-f1whylap/whylap/retrain@sha256:73a7f8f6b65d49552c7a65b6c63c5a416796aefe23028144dfccaac34a369ef5`
   (tag `live-auto`)

3. Point both live jobs at that exact image:
   ```
   gcloud run jobs update whylap-live-runner  --project ac215-f1whylap --region us-east1 --image <image above>
   gcloud run jobs update whylap-live-planner --project ac215-f1whylap --region us-east1 --image <image above>
   ```
   Result: both updated successfully.

**Not changed:** no job was started, no cluster was created, nothing was deleted. The Cloud Run website and the Monday retrain job were not touched.

**Cost:** one Cloud Build run, a few cents.

**Undo:** run the two `gcloud run jobs update` commands again with the previous image.

**Runner test (step 10b), same day:** `gcloud run jobs execute whylap-live-runner --project ac215-f1whylap --region us-east1 --update-env-vars WHYLAP_SESSION_KEY=11428 --wait` (Lusail race, already finished). Result: execution `whylap-live-runner-5d55w` completed successfully and stopped on its own. Cost: a few cents.

**Still to do:**
- After the planner's first scheduled run (Mon 2026-11-30, 10:00 UTC), check for three Abu Dhabi timers:
  `gcloud tasks list --queue whylap-live --location us-east1 --project ac215-f1whylap`
- Commit the owner's new `bash deploy/live_automation_setup.sh rebuild` mode, which does steps 1 to 3 above in one command without needing IAM Admin.
