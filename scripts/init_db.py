"""建库建表：依次执行 sql/ 下的脚本。

    docker compose up -d
    python scripts/init_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corridor.config import db_url                        # noqa: E402
from corridor.db import run_sql_file                      # noqa: E402


def main() -> None:
    print(f"连接 {db_url().rsplit('@', 1)[-1]}")
    for f in sorted((ROOT / "sql").glob("*.sql")):
        print(f"  执行 {f.name} ...")
        run_sql_file(f)
    print("建表完成，接着跑：python -m corridor.etl.load_all")


if __name__ == "__main__":
    main()
