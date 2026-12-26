"""A controller owns approval, custody and the exclusive cross-study claim. Pure memory."""
import csv
from threading import Lock

from .source import need
from .preflight import checked,fingerprint,token
from .gate import PROTOCOL,paired,source_lock


def exact(obj,fields,reason):
    need(type(obj) is dict and obj.keys()==set(fields.split()),reason)


def frozen_mask(roster,eligible):
    need(type(eligible) is dict,"eligibility")
    mask=eligible.copy()
    need(len(mask)==3374 and all(type(k) is str and type(v) is bool for k,v in mask.items())
         and all(p.local_id in mask for p in roster.points),"eligibility")
    return mask,fingerprint([[p.local_id,mask[p.local_id]] for p in roster.points])


def links(target,review,approval,claim,approval_sha256,claim_sha256):
    exact(review,"trial target_sha256 review_contract_sha256 report_sha256 windows accepted","review")
    exact(approval,"trial target_sha256 review_sha256 packet_set_sha256 authorized","approval")
    exact(claim,"trial target_sha256 approval_sha256 packet_set_sha256 consumed","claim")
    need(all(x["trial"]=="E022" and x["target_sha256"]==target["target_sha256"]
             for x in (review,approval,claim)),"wrong_observation_or_target")
    need(review["review_contract_sha256"]==target["review_contract_sha256"]
         and type(review["windows"]) is int and review["windows"]==364 and review["accepted"] is True,
         "review_contract")
    token(review["report_sha256"])
    need(approval["packet_set_sha256"]==claim["packet_set_sha256"]==target["packet_set_sha256"],
         "different_material")
    need(approval["authorized"]=="one_fixed_relative_delivery" and
         approval["review_sha256"]==fingerprint(review) and
         fingerprint(approval)==token(approval_sha256),"approval_pin")
    need(claim["consumed"] is True and claim["approval_sha256"]==approval_sha256 and
         fingerprint(claim)==token(claim_sha256),"claim_pin")


class _Prepared:
    __slots__=("_roster","_material","_check","_engine","_once")

    def __init__(self,roster,material,check,engine):
        self._roster,self._material,self._check,self._engine=roster,material,check,engine
        self._once=Lock()

    @property
    def packet_set_sha256(self):
        return self._material

    @property
    def preflight_sha256(self):
        return self._check

    def target(self,eligible,registration):
        """No packet input. The target precedes the independent review, approval and claim."""
        exact(registration,"trial engine scope freeze_sha256 gate_sha256 prediction_sha256 "
              "review_contract_sha256 cases","registration")
        need(registration["trial"]=="E022" and registration["engine"]=="aperture_pair"
             and registration["scope"] in ("six","ten"),"new_observation")
        keys=("freeze_sha256","gate_sha256","prediction_sha256","review_contract_sha256")
        pins={k:token(registration[k]) for k in keys}
        gate=paired(registration["cases"],{w for w,_,_ in self._roster.windows})
        need(registration["scope"]=="six" or gate["ten_passed"],"ten_gate")
        mask,mask_sha=frozen_mask(self._roster,eligible)
        body=dict(trial="E022",source_trial="E020",protocol_commit=PROTOCOL,engine="aperture_pair",
                  packet_set_sha256=self._material,preflight_sha256=self._check,
                  engine_files_sha256=self._engine,scope=registration["scope"],admission=gate,
                  eligible_sha256=mask_sha,eligible_count=sum(mask.values()),**pins)
        return dict(**body,target_sha256=fingerprint(body))

    def bind(self,eligible,registration,*,review,approval,claim,approval_sha256,claim_sha256):
        """Only after the controller's durable exclusive claim. An attempt consumes this instance."""
        need(self._once.acquire(False),"already_bound")
        target=self.target(eligible,registration)
        links(target,review,approval,claim,approval_sha256,claim_sha256)
        from .delivery import _Bound
        return _Bound(self._roster,target["eligible_sha256"],target["target_sha256"])


def prereg(proof,tables,inventory,*,journal,manifest,files):
    """Pure preflight. No packet content, directory traversal, prior receipt fetch or authorization."""
    try:
        roster,material,check=checked(proof,tables,inventory,journal,manifest)
        return _Prepared(roster,material,check,source_lock(files))
    except (TypeError,KeyError,AttributeError,csv.Error,OverflowError) as exc:
        raise ValueError("metadata_contract") from exc
