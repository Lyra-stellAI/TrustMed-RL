from selected_result_yield import Case, original_outcomes, update_history, yield_flags


def test_legacy_service_can_return_a_result_without_a_verified_fine_category_or_baseline():
    from collections import defaultdict
    from all_model_outcomes import flags
    service = "Laboratory/Clinical Chemistry"
    raw = {"verb":"order_tests","payload":[service],
           "observation":f"{service} — Serum panel: Normal."}
    old = defaultdict(list)
    fine, _, _, _, _ = original_outcomes(raw, Case([]), {}, None, legacy_matches=old)
    assert not fine
    assert flags(old,set()) == ([service.casefold()],[])


def test_exam_results_include_normal_findings_and_exclude_seen_evidence_from_new():
    from all_model_outcomes import acknowledged_and_exams, flags
    exam = "Physical examination/cardiovascular"
    raw = {"verb":"physical_examination","payload":["cardiovascular","respiratory"],
           "observation":"cardiovascular — Auscultation: Normal.\nrespiratory: Not available in record."}
    acknowledged, proof = acknowledged_and_exams(raw, {}, {(exam,"normal.")})
    assert acknowledged == {exam,"Physical examination/respiratory"}
    assert flags(proof,set()) == ([exam],[exam])
    assert flags(proof,{("text","auscultation","normal.")}) == ([exam],[])


def test_count_patient_evidence_by_selected_category_across_partial_orders():
    legacy, cat = "Laboratory/Hematology", "Laboratory/Hematology"
    case = Case([{"legacy":legacy, "served":"Blood count", "raw_name":"Blood count", "named":[cat],
                  "other":[], "post":False, "findings":"Normal.", "image":""}])
    raw = {"verb":"order_tests", "payload":[legacy, "Imaging/Ultrasound"],
           "observation":f"{legacy} — Blood count: Normal.\nImaging/Ultrasound: Not available in record."}
    results, ids, keys, na, taken = original_outcomes(raw,case,{},None)
    cross = {legacy.casefold():{cat}, "imaging/ultrasound":{"A","B"}}
    known, previous = set(), set()
    def check(selected):
        return yield_flags(selected,case,results,known,previous,na,cross,True,taken)
    flags, status, _, _ = check(cat)
    assert status == "verified_patient_result" and flags["observed_new_baseline"]
    assert check("A")[1] == "overlapping_broad_legacy_call_explicitly_empty"
    assert check("C")[1] == "selected_category_not_covered_by_executed_legacy_order"
    update_history(raw,case,{},None,known,previous,ids,keys)
    repeated = check(cat)[0]
    assert repeated["observed_any_stage"] and not repeated["observed_new_baseline"] and not repeated["chart_unseen_baseline"]


def test_reject_swapped_and_pending_images_but_count_a_real_followup_separately():
    legacy, cat = "Imaging/Ultrasound", "Imaging/Ultrasonography"
    chart = [{"legacy":legacy, "served":name, "raw_name":name, "named":[cat], "other":[],
              "post":post, "findings":finding, "image":asset}
             for name,post,finding,asset in (("Study",False,"Initial report.","case_img"),
                                             ("Study (post-treatment)",True,"Follow-up report.",""))]
    raw = {"verb":"order_tests", "payload":[legacy], "observation":
           f"{legacy} — Study: [image IMG-1 attached — interpretation to follow]\n"
           f"{legacy} — Study: [image pending — delivered with the next integrity check]"}
    case = Case(chart)
    aliases, image_check = {"IMG-1":"case_img#A"}, ({"case_img#A"},"case_img#A")
    def check():
        matched, _, _, na, taken = original_outcomes(raw,case,aliases,image_check)
        return yield_flags(cat,case,matched,set(),set(),na,{legacy.casefold():{cat}},True,taken)
    flags, status, _, proof = check()
    assert len(proof) == 1 and status == "only_swapped_image" and not flags["observed_any_stage"]
    raw["observation"] += f"\n{legacy} — Study (post-treatment): Follow-up report."
    flags = check()[0]
    assert flags["observed_any_stage"] and not flags["observed_baseline"]
