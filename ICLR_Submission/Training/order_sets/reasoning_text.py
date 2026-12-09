"""Remove machine-form actions and fully qualified menu literals quoted inside reasoning."""
import json
import re
from pathlib import Path

VERBS=r"(?:order_tests|physical_examination)"
CALL=re.compile(r"\b"+VERBS+r"\s*[:：(]",re.I)
TAG=re.compile(r"<\s*/?\s*(?:action|tool_call|function_call)\b[^>]*>",re.I)
BLOCK=re.compile(r"<\s*(action|tool_call|function_call)\b[^>]*>[\s\S]*?(?:<\s*/\s*\1\s*>|$)",re.I)
PAREN=re.compile(r"\([^()\n]*\b"+VERBS+r"\s*[:：][^()\n]*\)",re.I)
INLINE=re.compile(r"\b"+VERBS+r"\s*[:：(][^\n.!?;<>)]*\)?",re.I)
SERIALIZED=re.compile(r"""["'](?:name|verb)["']\s*:\s*["']"""+VERBS+r"""["']|["'](?:actual_action|executed_action|prior_workup|payload|tool_calls)["']\s*:""",re.I)


def legacy_arguments():
    return json.loads(Path(__file__).with_name("legacy_order_arguments.json").read_bytes())


class ReasoningText:
    def __init__(self,actions,legacy=None):
        self.legacy=legacy_arguments() if legacy is None else legacy
        literals=sorted(set(actions)|set(self.legacy),key=lambda s:(-len(s),s))
        def pattern(s):
            return re.escape(s).replace(r"\ ",r"\s+").replace("/",r"\s*/\s*").replace(r"\-",r"[\-\u2010-\u2015\u2212]")
        self.qualified=re.compile(r"(?<!\w)(?:"+"|".join(pattern(s) for s in literals)+r")(?!\w)",re.I)

    def __call__(self,text):
        if not isinstance(text,str): raise TypeError("reasoning must be a string")
        s=text
        if TAG.search(s):
            s=TAG.sub(" ",BLOCK.sub(" ",s))
        if CALL.search(s):
            s=INLINE.sub(" ",PAREN.sub(" ",s))
        if SERIALIZED.search(s):
            # Remove a pasted JSON payload while preserving prose on either side of the object.
            decoder=json.JSONDecoder()
            start=0;out=[]
            for match in re.finditer(r"\{",s):
                if match.start()<start: continue
                try: _,n=decoder.raw_decode(s[match.start():])
                except ValueError: continue
                end=match.start()+n
                if SERIALIZED.search(s[match.start():end]):
                    out.extend((s[start:match.start()]," "));start=end
            s="".join(out)+s[start:]
            if SERIALIZED.search(s):
                s="\n".join(line for line in s.splitlines() if not SERIALIZED.search(line))
        if "/" in s: s=self.qualified.sub(" ",s)
        if s==text: return text
        s=re.sub(r"\(\s*\)|\[\s*\]"," ",s)
        return re.sub(r"[^\S\n]+"," ",s).strip()
