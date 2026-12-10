import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from research_agent import cli_app, state_db, web_app


class ResponseTimingTest(unittest.TestCase):
    def test_response_timing_is_added_without_logging_query_parameters(self):
        handler = object.__new__(web_app.ResearchAgentHandler)
        handler._request_started_at = 1.0
        handler.command = "GET"
        handler.path = "/experiments?private=value"
        handler.send_header = Mock()
        handler.log_message = Mock()
        with patch.object(web_app.time, "perf_counter", return_value=2.25), \
             patch("http.server.BaseHTTPRequestHandler.end_headers") as finish:
            handler.end_headers()
        handler.send_header.assert_called_once_with("Server-Timing", "app;dur=1250.0")
        handler.log_message.assert_called_once_with(
            "slow_response method=%s path=%s duration_ms=%.1f", "GET", "/experiments", 1250.0
        )
        finish.assert_called_once_with()


class DefaultSelectionTest(unittest.TestCase):
    def test_empty_selection_uses_light_catalog_not_operations(self):
        with patch.object(cli_app, 'load_json', return_value={}), \
             patch.object(cli_app, 'load_catalog_experiments', return_value=[{'competition':'alpha'}]) as light, \
             patch.object(cli_app, 'load_experiments', side_effect=AssertionError('Full operations query')):
            self.assertEqual('alpha', cli_app.selected_competition())
            light.assert_called_once_with()

    def test_prefetched_catalog_and_explicit_selection_are_preserved(self):
        with patch.object(cli_app, 'load_catalog_experiments', side_effect=AssertionError('Duplicate catalog query')):
            with patch.object(cli_app, 'load_json', return_value={}):
                self.assertEqual('alpha', cli_app.selected_competition(experiments=[{'competition':'alpha'}]))
                self.assertEqual('', cli_app.selected_competition(experiments=[]))
            with patch.object(cli_app, 'load_json', return_value={'selected_competition':'beta'}):
                self.assertEqual('beta', cli_app.selected_competition(experiments=[{'competition':'alpha'}]))


class SchemaReadPerformanceTest(unittest.TestCase):
    def test_repeated_reads_do_not_run_ddl_or_update_schema_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.sqlite3'
            state_db.initialize_state_db(path)
            with closing(sqlite3.connect(path)) as db:
                before=db.execute("SELECT updated_at FROM schema_meta WHERE key='schema_version'").fetchone()[0]
            statements=[]
            original=state_db.connect_state_db
            def traced(db_path=None):
                db=original(db_path)
                db.set_trace_callback(statements.append)
                return db
            with patch.object(state_db,'connect_state_db',side_effect=traced), \
                 patch.object(state_db,'_initialize_schema',wraps=state_db._initialize_schema) as initialize:
                for _ in range(3):
                    state_db.initialize_state_db(path)
                    state_db.get_best_trial('demo',path)
                    state_db.list_pending_actions('demo',path)
                initialize.assert_not_called()
            writes=[sql for sql in statements if sql.lstrip().split(' ',1)[0].upper() in {'CREATE','ALTER','INSERT','UPDATE','DELETE'}]
            self.assertEqual([],writes)
            with closing(sqlite3.connect(path)) as db:
                after=db.execute("SELECT updated_at FROM schema_meta WHERE key='schema_version'").fetchone()[0]
            self.assertEqual(before,after)

    def test_replaced_database_and_changed_schema_are_initialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.sqlite3'
            state_db.initialize_state_db(path)
            path.rename(Path(tmp)/'backup.sqlite3')
            with closing(sqlite3.connect(path)):
                pass
            state_db.initialize_state_db(path)
            with closing(sqlite3.connect(path)) as db, db:
                self.assertTrue(db.execute("SELECT name FROM sqlite_master WHERE name='trials'").fetchone())
                db.execute('ALTER TABLE trials DROP COLUMN plan_summary')
            with patch.object(state_db,'_initialize_schema',wraps=state_db._initialize_schema) as initialize:
                state_db.initialize_state_db(path)
                state_db.initialize_state_db(path)
                self.assertEqual(1,initialize.call_count)
            with closing(sqlite3.connect(path)) as db:
                self.assertIn('plan_summary',[row[1] for row in db.execute('PRAGMA table_info(trials)')])

    def test_concurrent_first_access_runs_initialization_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.sqlite3'
            with patch.object(state_db,'_initialize_schema',wraps=state_db._initialize_schema) as initialize:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(lambda _:state_db.initialize_state_db(path),range(8)))
                self.assertEqual(1,initialize.call_count)


class CatalogCachePerformanceTest(unittest.TestCase):
    def setUp(self):
        web_app._invalidate_experiments_cache()
        self.addCleanup(web_app._invalidate_experiments_cache)

    def test_ttl_starts_when_loading_finishes(self):
        clock=[0.0]
        def load():
            clock[0]+=100
            return [{'competition':'alpha'}]
        with patch.object(web_app.time,'monotonic',side_effect=lambda:clock[0]), \
             patch.object(web_app,'load_catalog_experiments',side_effect=load) as loader:
            web_app._load_experiments_safely()
            web_app._load_experiments_safely()
            self.assertEqual(1,loader.call_count)

    def test_parallel_cache_misses_share_one_load(self):
        entered=threading.Event()
        release=threading.Event()
        def load():
            entered.set()
            if not release.wait(5):
                raise TimeoutError('Test synchronization')
            return [{'competition':'alpha'}]
        with patch.object(web_app,'load_catalog_experiments',side_effect=load) as loader:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(web_app._load_experiments_safely) for _ in range(4)]
                self.assertTrue(entered.wait(5))
                release.set()
                self.assertTrue(all(f.result()==[{'competition':'alpha'}] for f in futures))
            self.assertEqual(1,loader.call_count)

    def test_invalidation_during_load_does_not_publish_stale_cache(self):
        def stale():
            web_app._invalidate_experiments_cache()
            return [{'competition':'old'}]
        with patch.object(web_app,'load_catalog_experiments',side_effect=stale) as loader:
            # Trigger invalidation inside the in-flight load, not before it starts.
            web_app._load_experiments_safely()
            self.assertIsNone(web_app._experiments_cache)
            loader.side_effect=None
            loader.return_value=[{'competition':'new'}]
            self.assertEqual([{'competition':'new'}],web_app._load_experiments_safely())

    def test_warmup_is_single_flight_and_has_a_cooldown(self):
        jobs=[]
        clock=[100.0]
        class FakeThread:
            def __init__(self,*,target,**kwargs):
                self.target=target
            def start(self):
                jobs.append(self.target)
        with web_app._dashboard_warmup_lock:
            web_app._dashboard_warmup_running=False
            web_app._dashboard_warmup_last.clear()
        try:
            with patch.object(web_app.threading,'Thread',FakeThread), \
                 patch.object(web_app.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(web_app,'app_state',return_value={}), \
                 patch.object(web_app,'_cached_trial_table_data',return_value={}):
                for _ in range(5):
                    web_app._warm_catalog_dashboard_state([{'competition':'alpha'}])
                self.assertEqual(1,len(jobs))
                jobs[0]()
                web_app._warm_catalog_dashboard_state([{'competition':'alpha'}])
                self.assertEqual(1,len(jobs))
                clock[0]+=web_app._APP_STATE_CACHE_IDLE_TTL_SECONDS+1
                web_app._warm_catalog_dashboard_state([{'competition':'alpha'}])
                self.assertEqual(2,len(jobs))
                jobs[1]()
        finally:
            with web_app._dashboard_warmup_lock:
                web_app._dashboard_warmup_running=False
                web_app._dashboard_warmup_last.clear()

    def test_warmup_start_failure_does_not_fail_catalog_or_disable_retries(self):
        with web_app._dashboard_warmup_lock:
            web_app._dashboard_warmup_running=False
            web_app._dashboard_warmup_last.clear()
        with patch.object(web_app.threading,'Thread') as thread:
            thread.return_value.start.side_effect=RuntimeError('No background thread available')
            web_app._warm_catalog_dashboard_state([{'competition':'alpha'}])
            self.assertFalse(web_app._dashboard_warmup_running)
            web_app._warm_catalog_dashboard_state([{'competition':'alpha'}])
            self.assertEqual(2,thread.call_count)
