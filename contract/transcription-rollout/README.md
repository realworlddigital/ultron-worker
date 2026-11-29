# Catalog transcription rollout

1. Apply `apollo-backbone.patch` to the Backbone repository. It adds the optional
   `data.transcript` contract, makes existing transcripts survive legacy asset writes,
   and tests asset reads as Shuna. Land this first and redeploy Backbone API. Rebase
   the semantic provenance card `tsk_3164a1e10f3d4c5b9961` over it. The transcript is
   a separate optional field and does not alter either provenance or embedding.
   Use the manifest below on the **Backbone companion PR** so revision verification
   checks the Backbone merge SHA.

   ```go-live
   {"steps":[{"type":"redeploy_backbone_api","target":"backbone-api"}],
    "verify":{"kind":"backbone_revision"}}
   ```

2. Apply `embed-assets.patch` to the pending `gilfoyle/tsk_c19dd40312464dddbf5c`
   Ultron branch. Keep both changes if the publishing code needs rebasing. Transcribe
   after looking up the content hash and before computing any inline embedding, so
   the embedding sees the same transcript the catalog will receive. The standalone
   embedding job also refreshes old vectors when it next visits the transcribed records.
3. On the Surface, install or update with the `transcribe` extra enabled. Set
   `params.transcription_model` on the normal `catalog_publish` jobs consuming
   watcher/`vision_tag` indexes. Existing jobs without it remain unchanged.
4. Backfill Natick with a fresh `catalog_publish` job on `local-ultron`. Use an
   unused report filename and a budget appropriate for CPU inference. The job's
   top-level `model` is included for Backbone versions that require it.
   `params.transcription_model` is what enables local decoding. For example:

   ```json
   {
     "kind": "catalog_publish",
     "model": "small",
     "inputs": ["GUILD-RAW-Media/Guild Hall/2026-10-GH NATICK"],
     "output": "GUILD-RAW-Media/_publish/natick-transcription.json",
     "budget_minutes": 360,
     "params": {
       "org": "guild_hall",
       "transcription_model": "small"
     }
   }
   ```

5. Reconcile the publish report against the expected 67 existing asset IDs. Every
   source audio/video should have `has_transcript: true`. A silent source has
   empty text and segments, while images have no transcript. Resolve any failures
   before counting the backfill complete.
6. Read `mas_54dc10b83109b92bb5cfac52` as Shuna through the catalog and compare
   its speech with the known keep ranges using segment overlap
   (`start_s < keep_end_s`, `end_s > keep_start_s`). Spot-check the first and
   last spoken words against playback within each range. Compare before and after
   IDs, and run a fresh publish with a different report filename to confirm no
   transcript inference or duplicate asset creation. A later embedding pass
   should refresh affected vectors once and then skip them on its next pass.
