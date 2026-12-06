from kdbagent.grouped import mixed_headers
from kdbagent.ingest import local_trial_count

def test_trial_scope():
    assert not local_trial_count(3600,"3600 evaluation trials across 6 robots","Task")
    assert not local_trial_count(10,"10 trials per task","Average")
    assert not local_trial_count(20,"20 demonstrations and 10 trials","Task")
    assert local_trial_count(10,"10 rollouts per task","Task")

def test_mixed():
    def words(*xs):
        return [dict(x0=x-1,x1=x+1) for x in xs]
    cols=words(10,30,50,70)
    assert [len(h) for h in mixed_headers(words(10,40,70),words(30,50),cols)]==[1,2,2,1]
    assert not mixed_headers(words(10,40,70),words(30,30),cols)
