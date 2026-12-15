from rcpaper.claims import CLAIMS, check


def test_every_prose_claim_matches_results(layout):
    results = check(layout)
    assert len(results) == len(CLAIMS)
    bad = [(r.claim.name, r.found, r.value, r.claim.expected) for r in results if not r.ok]
    assert not bad, bad
