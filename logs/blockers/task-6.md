## Missing Dependency
- Module: redis
- Needed by: src/flytetorch/dataset/cache.py
- Error: ModuleNotFoundError: No module named 'redis'
- Note: Listed in pyproject.toml dependencies but not installed in venv. Cache module uses conditional import to allow tests to run with mocked Redis.
