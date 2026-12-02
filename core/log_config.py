# core/log_config.py
"""
入口程式 (evaluate.py、zephyr_repair_bench.run_evaluation、tools/ 與 release/ 的腳本) 共用的 logging 設定。
被 import 的模組不設定 root logger，只有入口程式呼叫 configure_logging()。

Logging setup shared by the entry points (evaluate.py, zephyr_repair_bench.run_evaluation, the tools/ and
release/ scripts). Imported modules never configure the root logger; only entry points call configure_logging().
"""
import logging


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
