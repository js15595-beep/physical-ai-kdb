from kdbagent.sections import reference_cuts as cuts

def test_dotted_resume():
    assert cuts(["Body\nReferences\n[1] Work","A. Smith, B. Chen. Conference, 2024.","A. Contributions\nText","More"] )=={0:"Body\n",1:"",2:"\nA. Contributions\nText"}

def test_mixed():
    r=cuts(["Body\nReferences\n[1] Work\nA. Results\nData"])[0]
    assert "Body" in r and "Data" in r and "Work" not in r

def test_figures():
    assert "Fig" in cuts(["References","Fig. 3 Data\nA Data Statistics\nBody"])[1]

def test_tail():
    assert cuts(["References","Zhou (2019) Paper\nA Implementation Details\nText"])[1].strip()=="A Implementation Details\nText"

def test_no_appendix():
    assert not cuts(["Bibliography","A. Jones and B. Lee, 2021.\nA. Smith"])[1]

def test_explicit():
    assert "text" in cuts(["References","APPENDIX A\ntext"])[1]
