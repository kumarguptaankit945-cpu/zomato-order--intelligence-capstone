import re
ALLOW={'support.example.com'}
def sanitize(text):
 text=re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}','[EMAIL REDACTED]',text)
 text=re.sub(r'(?<!\d)(?:\+?1[- .]?)?\d{10}(?!\d)','[PHONE REDACTED]',text)
 text=re.sub(r'(?<!\d)(?:\d[ -]*?){16}(?!\d)','[CARD REDACTED]',text)
 text=re.sub(r'https?://[^\s]+',lambda m:m.group(0) if any(d in m.group(0) for d in ALLOW) else '[LINK REMOVED]',text)
 return text
