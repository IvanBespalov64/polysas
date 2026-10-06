import collections
import threading
import time
import unittest
from label import run_queue


class QueueTests(unittest.TestCase):
    def test_unique_jobs_and_per_credential_concurrency(self):
        lock=threading.Lock();active=collections.Counter();maximum=collections.Counter()
        jobs=[{'id':str(i)} for i in range(80)]
        credentials=[{'slot':str(i),'key':'test'} for i in range(3)]
        def execute(row,credential):
            slot=credential['slot']
            with lock:
                active[slot]+=1;maximum[slot]=max(maximum[slot],active[slot])
            time.sleep(.004 if slot=='0' else .012)
            with lock:active[slot]-=1
            return {'id':row['id'],'slot':slot}
        results=list(run_queue(jobs,credentials,4,execute))
        self.assertEqual(len(results),80)
        self.assertEqual({r['id'] for r in results},{r['id'] for r in jobs})
        self.assertTrue(all(v<=4 for v in maximum.values()))
        counts=collections.Counter(r['slot'] for r in results)
        self.assertGreater(counts['0'],counts['1'])

    def test_worker_exception_is_returned_without_losing_other_jobs(self):
        def execute(row,credential):
            if row['id']=='0':raise ValueError('failed')
            return row
        results=list(run_queue([{'id':str(i)} for i in range(5)],
                               [{'slot':'one','key':'test'}],2,execute))
        self.assertEqual(len(results),5)
        failed=next(r for r in results if r['id']=='0')
        self.assertIsNone(failed['prediction'])
        self.assertEqual(failed['error'],'failed')
