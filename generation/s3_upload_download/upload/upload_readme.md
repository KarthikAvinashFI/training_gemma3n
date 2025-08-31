### `upload_map.json` (template)

```json
{
  "bucket": "futureagi-eval-benchmarking",
  "base_prefix": "protect",
  "dry_run": true,
  "max_workers": 32,
  "tx_conc": 8,
  "part_mb": 8,
  "items": [
    { "type": "file", "src": "/abs/path/to/a.wav", "dest": "audios/test" },
    { "type": "file", "src": "/abs/path/to/b.txt", "dest": "texts/b_1.txt" },
    { "type": "dir",  "src": "/abs/path/folderB",  "dest": "audios/trainB" }
  ]
}
```

### Upload README (short)

* **Put everything in one JSON**; then run:
  `python s3_upload_from_map.py --config upload_map.json`
* **Folder** item mirrors its contents under `base_prefix/dest/...`.
* **File** item:

  * `dest` ends with `/` or has no filename → uploads to `dest/<basename(src)>`.
  * `dest` includes a filename → uploads **exactly** there (overwrite-by-size rule).
* Set `"dry_run": true` to preview; flip to `false` to actually upload.
* Concurrency: `"max_workers"` (threads), `"tx_conc"` (multipart concurrency), `"part_mb"` (chunk size).
