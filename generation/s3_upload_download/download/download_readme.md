### `download_map.json` (template) - `s3_download_from_map.py`

```json
{
  "bucket": "futureagi-eval-benchmarking",
  "base_prefix": "protect",
  "dry_run": true,
  "max_workers": 32,
  "items": [
    { "type": "file",   "src": "audios/test/a.wav", "dest": "/tmp/test_downloads/" },
    { "type": "prefix", "src": "audios/trainB",     "dest": "/tmp/trainB_mirror" }
  ]
}
```
ownload README (short)

* Put everything in one JSON, then run:
  `python s3_download_from_map.py --config download_map.json`
* **file** item:

  * `dest` ends with `/` or points to an existing directory → save to `dest/<basename(key)>`.
  * Else → save **exactly** to that file path.
* **prefix** item: mirrors entire prefix under `dest/...` with the same sub-structure.
* `"dry_run": true` previews the plan; set to `false` to actually download.
* Concurrency: `"max_workers"` (threads).

---
