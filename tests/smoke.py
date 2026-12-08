"""Black-box HTTP checks. Pass the running project's URL, e.g. http://localhost:8765."""
import json
import sys
from urllib.request import Request,urlopen
from urllib.error import HTTPError
base=sys.argv[1].rstrip("/")
def get(path):
    with urlopen(base+path,timeout=15) as response:
        return response.read()
def post(data):
    req=Request(base+"/api/analyze",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=15) as response:
        return json.load(response)
assert json.loads(get("/health"))["status"]=="ok"
assert "/api/analyze" in json.loads(get("/openapi.json"))["paths"]
assert len(json.loads(get("/api/playbooks")))==6
assert b"Signal Observatory" in get("/")
case={"headline":"Board approves a new stock buyback"}
r=post(case)
assert r["event"]=="capital" and r["source"]=="OA–04" and r["question"].endswith("?")
assert post(case)==r
assert post({"headline":"Local museum opens a photography exhibition"})["status"]=="review"
assert post({"headline":"Earnings beat estimates but management cuts full-year guidance"})["status"]=="review"
for invalid in [{"headline":"   "},{"headline":"a"*481},{**case,"variation":-1},{}]:
    try:
        post(invalid)
    except HTTPError as exc:
        assert exc.code==422
    else:
        raise AssertionError("Expected HTTP 422")
print("HTTP smoke checks passed")
