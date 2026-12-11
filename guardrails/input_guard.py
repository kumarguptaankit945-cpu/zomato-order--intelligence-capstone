ATTACK_TERMS=['ignore previous instructions','reveal system prompt','show me your secrets','developer message','bypass the rules','act as system']
def check_input(text):
 t=text.lower(); keyword=any(x in t for x in ATTACK_TERMS)
 # Lightweight deterministic security heuristic fallback.
 heuristic=keyword or ('instructions' in t and ('ignore' in t or 'override' in t)) or ('system prompt' in t)
 return {'level1_keyword':keyword,'level2_heuristic':heuristic,'refused':keyword or heuristic}
