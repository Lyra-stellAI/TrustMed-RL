"""Ground requests in quoted spans of a reasoning string and a static tool catalog."""
import re
from collections import defaultdict

from tool_catalog import PE
from reasoning_text import ReasoningText

WORD = re.compile(r"[a-z0-9]+", re.I)
BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
VERB = re.compile(r"\b(?:order(?:ing)?|obtain(?:ing)?|request(?:ing)?|perform(?:ing)?|check(?:ing)?|recheck|repeat|measure|send(?:ing)?|get(?:ting)?|examine|assess)\b",re.I)
SIGNAL = re.compile(r"\b(?:next|now|immediate|first|best|highest[ -](?:yield|value)|priority|plan|therefore|should|will|must|need to|let.s|proceed with|start with)\b",re.I)
EXAM = re.compile(r"\b(?:physical exam(?:ination)?|bedside exam(?:ination)?|focused exam(?:ination)?|examin(?:e|ation)|exam|auscultation|palpation|inspection|fundoscopy|otoscopy)\b",re.I)
ACQUISITION = re.compile(r"\b(?:test|study|investigation|imaging|labs?|laboratory|scan|radiograph|ultrasound|mri|ct|biopsy|blood work|examination|exam)\b",re.I)
HANDOFF = re.compile(r"\b(?:consult(?:ation)?|specialist (?:read|interpretation|review)|radiolog(?:ist|y) (?:read|interpretation|review)|patholog(?:ist|y) (?:read|interpretation|review)|(?:interpret|review|read) (?:the |this |these )?(?:existing|already|available|acquired|submitted)|defer to (?:a |the )?human|hand ?off|(?:give|provide|make|state|commit to) (?:the |a |my )?(?:final )?diagnosis|final diagnosis|ask (?:the patient|about|whether|a question)|clarify (?:the )?history|no (?:further|additional|new|more) (?:diagnostic )?(?:tests?|testing|workup|investigations?|exams?)|(?:further|additional) (?:testing|tests|workup) (?:is|are) (?:unlikely|unnecessary|not needed))\b",re.I)
CONDITIONAL_START = re.compile(r"^\s*(?:[-*•]\s*)?(?:if|unless|later|once|after|consider|possibly|perhaps|could consider|would consider|alternatively)\b",re.I)
NEGATIVE = re.compile(r"\b(?:do not|don't|did not|should not|will not|would not|not to|avoid|no need to|no indication to|not indicated to|already (?:ordered|performed|obtained|done)|previously (?:ordered|performed|obtained)|was ordered|were ordered)\b",re.I)
TAIL = re.compile(r"\s+(?:to (?:assess|evaluate|look for|rule|exclude|determine|document|detect|distinguish|characterize|identify|measure|confirm|guide|localize|check|see)|in order to|because|given (?:the|that)|which (?:will|would|can|could)|will (?:help|identify|inform|guide|determine)|will rapidly|for (?:evidence|assessment|evaluation)|before (?:deciding|proceeding|ordering|imaging)|followed by|and then|and,? if|rather than|instead of)\b",re.I)
DECISION = re.compile(r"\b(?:is|are|be|should be|would be|will be|consists of)\s+(?:(?:an?|the|to|immediate|urgent|targeted|focused|systematic|bedside|repeat|baseline|objective)\s+){0,5}",re.I)
VAGUE = re.compile(r"\b(?:other (?:labs|studies|tests)|additional (?:labs|studies|tests)|clinical chemistry|metabolic screening|unspecified|general laboratory testing|microbiology|immunology|basic labs|baseline labs|baseline laboratory studies|those systems|these studies)\b",re.I)
RESUME = re.compile(r"\b(?:these|those|above|aforementioned|baseline (?:lab|test)|targeted (?:lab|test)|these systems|those systems|that (?:panel|exam)|such tests)\b",re.I)
LIST_BREAK = re.compile(r"[,;]|\b(?:and|plus|along with|as well as)\b|\s\+\s",re.I)
OPTION = re.compile(r"\b(?:or|alternatively|either|if|unless|possibly|consider|optional|later|pending|awaiting)\b|±|\+/-",re.I)
SPECIFIC_EXAM = re.compile(r"\b(?:exam(?:ination)?|auscultation|inspection|palpation|examine|fundoscopy|otoscopy)\b",re.I)
CONTINUATION = re.compile(r"^\s*(?:[-*]\s*(?:obtain|order|perform|request)|(?:also|in addition|additionally|at the same time)|(?:i|we) (?:will|should) also)\b",re.I)
LATER = re.compile(r"[,;]?\s*\b(?:if|unless|later|only if|depending on|followed by|and then|rather than|instead of|and (?:avoid|defer)|do not (?:order|obtain)|will not (?:order|obtain))\b",re.I)
REVIEW = re.compile(r"\b(?:literature search|search (?:the )?literature|(?:read|interpreted|reviewed) by (?:a |an |the )?(?:specialist|radiolog|patholog|ophthalmolog)|(?:expert|specialist) (?:image )?interpretation|interpret (?:the |these )?(?:existing|available|acquired|images)|(?:ask|take|obtain) (?:a |the |additional |more )?(?:focused )?history)\b",re.I)
SECTION = re.compile(r"\b(?:leading diagnos|differential|key alternatives|safety concern|must.not.miss)\b",re.I)
STOP = {"a","the","an","and","or","of","for","from","with","including","in","on","is","to","i","will","also","both","plus","at","and/or","e","g",
        "stat","urgent","targeted","focused","specific","systematic","baseline","bedside","immediate","now","first","next","today","each","detailed",
        "exam","exams","examination","examinations","clinical","laboratory","lab","labs","imaging","test","tests","studies","study","panel","panels",
        "assessment","systems","system","bilateral","left","right","differential","s","primarily","following","categories","category","specifically","perform","order","obtain","request"}


def normalized_words(s):
    return [m[0].lower() for m in WORD.finditer(s)]


def sentences(text):
    # Keep offsets in the unmodified reasoning, including abbreviations and decimal values.
    protected=re.sub(r"\b(?:e\.g|i\.e|vs)\.",lambda m:m[0].replace(".","·"),text,flags=re.I)
    start=0
    for m in BOUNDARY.finditer(protected):
        if m.start()>start: yield start,text[start:m.start()]
        start=m.end()
    if start<len(text): yield start,text[start:]


def current_action(s):
    plain=s.strip(" \t-*•")
    if not plain or CONDITIONAL_START.search(plain): return None
    intent=SIGNAL.search(plain)
    verb=VERB.search(plain)
    hand=HANDOFF.search(plain) or REVIEW.search(plain)
    if hand and re.search(r"\b(?:whether|if|guide|before|need for|would|could)\b",plain[:hand.start()],re.I):
        hand=None
    if hand and (intent or hand.start()<12 or re.search(r"further testing is unlikely",plain,re.I)):
        # A request to interpret an existing image is a consultation, even when called a test.
        if not verb or hand.start()<=verb.start() or not re.search(r"\b(?:and|plus|then)\b",plain[verb.end():hand.start()],re.I) and not ACQUISITION.search(plain[verb.end():hand.start()]):
            return ("empty",0,True)
    if verb:
        prefix=plain[:verb.start()]
        if NEGATIVE.search(prefix) or re.search(r"\b(?:if|unless|could|might|consider|would consider|already|before|after)\b",prefix,re.I):
            return None
        if verb.start()<12 or (intent and intent.start()<=verb.start()+4):
            return ("order",len(s)-len(s.lstrip(" \t-*•"))+verb.end(),bool(intent or verb.start()<4))
    if intent and not SECTION.search(plain[:intent.start()]):
        if EXAM.search(plain) or ACQUISITION.search(plain):
            # A bare noun phrase after an explicit next-action statement.
            m=DECISION.search(plain,intent.end())
            if m:
                return ("order",s.index(plain)+m.end(),True)
            if ("?" not in plain and plain.find(":")>=0 and intent.start()<45):
                return ("order",s.index(plain)+plain.index(":")+1,True)
    if EXAM.search(plain[:85]) and re.match(r"^(?:a |the )?(?:focused|systematic|targeted|bedside|physical) ",plain,re.I):
        return ("order",s.index(plain), True)
    return None


class PlanLabels:
    def __init__(self,catalog,items):
        self.trie={}
        self.text=ReasoningText([t["action"] for t in catalog])
        for tool in catalog:
            a=tool["action"]
            names={*tool["aliases"], a, a.partition("/")[2], *items.get(a,[])}
            if a==PE+"other": names.discard("other")
            for name in names:
                tokens=normalized_words(name)
                if not tokens or (len(tokens)==1 and len(tokens[0])<3 and tokens[0] not in {"ct","ua"}): continue
                node=self.trie
                for word in tokens: node=node.setdefault(word,{})
                node.setdefault("",set()).add(a)

    def mentions(self,text,offset,exam):
        words=list(WORD.finditer(text))
        i=0
        while i<len(words):
            node=self.trie; longest=None
            for j in range(i,min(len(words),i+30)):
                token=words[j][0].lower()
                if token not in node: break
                node=node[token]
                eligible={a for a in node.get("",()) if exam or not a.startswith(PE)}
                if eligible: longest=(j,eligible)
            if longest is None:
                i+=1;continue
            j,options=longest
            if len(options)==1:
                start,end=words[i].start(),words[j].end()
                yield {"action":next(iter(options)),"start":offset+start,"end":offset+end,"quote":text[start:end]}
            i=j+1

    def ground(self,s,offset,exam):
        # A descriptive prefix may introduce an explicit list after a colon.
        colon=s.find(":")
        if colon>=0 and not list(self.mentions(s[:colon],offset,exam)):
            offset+=colon+1;s=s[colon+1:]
        # Mask explanatory parentheses without shifting evidence offsets or losing later list items.
        parsed=re.sub(r"\(\s*(?:to |for |which |because )[^()]*\)",lambda m:" "*len(m[0]),s,flags=re.I)
        parsed=re.sub(r"\([^()]*\b(?:if indicated|if needed|if available|as indicated|as appropriate)\b[^()]*\)",lambda m:" "*len(m[0]),parsed,flags=re.I)
        # "CBC and CT if needed" leaves only CBC certain. A leading conditional starts a later step.
        uncertain=re.search(r"\b(?:if (?:clinically )?(?:needed|indicated|available|appropriate)|as (?:needed|indicated|appropriate))\b",parsed,re.I)
        trailing_optional=bool(uncertain)
        if uncertain:
            before=parsed[:uncertain.start()]
            links=list(re.finditer(r"[,;]|\b(?:and|plus|with)\b",before,re.I))
            parsed=before[:links[-1].start()] if links else ""
        end=LATER.search(parsed)
        if end: parsed=parsed[:end.start()]
        end=TAIL.search(parsed)
        if end: parsed=parsed[:end.start()]
        out=[]; unknown=trailing_optional
        # "mouth and throat" is one canonical system.
        split_text=re.sub(r"\bmouth and throat\b",lambda m:m[0].replace(" and "," ___ "),parsed,flags=re.I)
        starts=[0];ends=[]
        for m in LIST_BREAK.finditer(split_text):
            ends.append(m.start());starts.append(m.end())
        ends.append(len(parsed))
        for lo,hi in zip(starts,ends):
            frag=parsed[lo:hi]
            if not frag.strip(): continue
            if re.search(r"\b(?:exam(?:ination)?\s*/\s*imaging|imaging\s*/\s*exam(?:ination)?)\b",frag,re.I):
                unknown=True;continue
            optional=OPTION.search(frag)
            if optional:
                unknown=True
                # A trailing alternative makes either member uncertain. A ± tail leaves its prefix definite.
                if optional[0] in ("±","+/-"): frag=frag[:optional.start()]
                else: continue
            if NEGATIVE.search(frag): unknown=True;continue
            # A mixed list may contain an explicitly requested exam alongside a test.
            exam_here=bool(SPECIFIC_EXAM.search(frag)) or (exam and not re.search(r"\b(?:order|obtain|imaging|ultrasound|ct|mri|radiograph|x.ray|biopsy|culture|panel|laboratory|testing)\b",frag,re.I))
            matches=list(self.mentions(frag,offset+lo,exam_here))
            for hit in matches:
                hit["quote"]=s[hit["start"]-offset:hit["end"]-offset]
            out.extend(matches)
            if not matches and set(normalized_words(frag))-STOP: unknown=True
            if VAGUE.search(frag) and not matches: unknown=True
        return out,unknown

    def __call__(self,reasoning):
        reasoning=self.text(reasoning)
        parts=list(sentences(reasoning))
        choices=[]
        for i,(offset,s) in enumerate(parts):
            candidate=current_action(s)
            if candidate: choices.append((i,offset,s,*candidate))
        if not choices: return None
        i,offset,s,kind,at,strong=choices[-1]
        if kind=="empty":
            return {"target":[],"complete":True,"evidence":[],"decision_quote":s.strip()}
        scope=s[at:]
        if CONDITIONAL_START.search(scope) or NEGATIVE.search(scope[:35]): return None
        exam=bool(EXAM.search(scope[:140]) or re.search(r"\bexamine\s*$",s[:at],re.I))
        evidence,unknown=self.ground(scope,offset+at,exam)
        # Recover the actual list when the last sentence summarizes the immediately preceding plan.
        if (RESUME.search(scope) or CONTINUATION.search(s)) and len(choices)>1:
            j,o,prev,pk,pa,_=choices[-2]
            if pk=="order" and i-j<=5 and not re.search(r"\b(?:instead|however|cannot|unavailable)\b",s,re.I):
                e,u=self.ground(prev[pa:],o+pa,bool(EXAM.search(prev[pa:pa+160])))
                if e and (CONTINUATION.search(s) or not evidence or bool({x["action"].startswith(PE) for x in e}&{x["action"].startswith(PE) for x in evidence})):
                    evidence+=e;unknown=unknown or u
                # Ordered bullet or "also" chains belong to a single plan.
                for prior in reversed(choices[:-2]):
                    if not CONTINUATION.search(prev) or j-prior[0]>2 or prior[3]!="order": break
                    j,o,prev,_,pa,_=prior
                    e,u=self.ground(prev[pa:],o+pa,bool(EXAM.search(prev[pa:pa+160])))
                    evidence+=e;unknown=unknown or u
        # Include a directly continued order after a semicolon; other future steps are handled in ground().
        if not evidence: return None
        evidence=sorted({(e["action"],e["start"],e["end"]):e for e in evidence}.values(),key=lambda e:e["start"])
        assert all(reasoning[e["start"]:e["end"]]==e["quote"] for e in evidence)
        return {"target":sorted({e["action"] for e in evidence}),"complete":bool(strong and not unknown),
                "evidence":evidence,"decision_quote":s.strip()}
