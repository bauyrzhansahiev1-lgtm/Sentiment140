"""Sentiment140 Studio: original classifier, multilingual input and model explanations."""
import html
import json
from urllib.parse import urlencode
from urllib.request import urlopen
import streamlit as st
from engine import SentimentModel

LANGUAGES = {'Казахский':'kk-KZ','Русский':'ru-RU','Английский':'en-GB','Турецкий':'tr-TR','Узбекский':'uz-UZ','Кыргызский':'ky-KG','Китайский':'zh-CN','Японский':'ja-JP','Корейский':'ko-KR','Немецкий':'de-DE','Французский':'fr-FR','Итальянский':'it-IT','Испанский':'es-ES','Арабский':'ar-SA','Хинди':'hi-IN','Украинский':'uk-UA','Португальский':'pt-PT','Тайский':'th-TH','Вьетнамский':'vi-VN','Индонезийский':'id-ID'}

# A small editorial glossary is used only for linguistic hints, not for prediction.
GLOSSARY = {
    'love': ('любить, обожать', 'Выражает сильную симпатию или привязанность.'),
    'like': ('нравиться', 'Может выражать одобрение; отрицание меняет смысл.'),
    'liked': ('понравилось', 'Обычно обозначает положительное впечатление, если нет отрицания.'),
    'happy': ('счастливый, довольный', 'Описывает радость или удовлетворение.'),
    'great': ('отличный', 'Обычно выражает высокую оценку.'),
    'wonderful': ('прекрасный', 'Выражает восхищение или положительную оценку.'),
    'beautiful': ('красивый, прекрасный', 'Может выражать эстетическое удовольствие.'),
    'amazing': ('потрясающий', 'Обычно выражает восторг, но смысл зависит от контекста.'),
    'awesome': ('потрясающий', 'Часто используется для выражения одобрения.'),
    'excellent': ('превосходный', 'Указывает на высокую оценку качества.'),
    'good': ('хороший', 'Обычно обозначает положительное качество.'),
    'best': ('лучший', 'Выражает высокую сравнительную оценку.'),
    'enjoy': ('получать удовольствие', 'Передаёт удовольствие от происходящего.'),
    'enjoyed': ('получил удовольствие', 'Может обозначать приятный опыт.'),
    'thanks': ('спасибо', 'Часто передаёт благодарность.'),
    'thank you': ('спасибо', 'Выражает благодарность.'),
    'helpful': ('полезный', 'Обычно указывает на положительную оценку помощи.'),
    'perfect': ('идеальный', 'Означает очень высокую оценку.'),
    'satisfied': ('довольный', 'Передаёт удовлетворение результатом.'),
    'hate': ('ненавидеть', 'Выражает сильное неприятие или неприязнь.'),
    'hated': ('ненавидел', 'Выражает сильное неприятие.'),
    'terrible': ('ужасный', 'Указывает на резко отрицательную оценку.'),
    'awful': ('ужасный', 'Часто выражает сильное недовольство.'),
    'bad': ('плохой', 'Обычно выражает отрицательную оценку качества.'),
    'worst': ('худший', 'Выражает крайне низкую сравнительную оценку.'),
    'sad': ('грустный', 'Описывает печаль.'),
    'unhappy': ('несчастный, недовольный', 'Описывает отсутствие удовлетворения.'),
    'angry': ('злой, сердитый', 'Описывает раздражение или гнев.'),
    'disappointed': ('разочарованный', 'Указывает на несоответствие ожиданиям.'),
    'disappointing': ('разочаровывающий', 'Указывает на отрицательное впечатление от результата.'),
    'boring': ('скучный', 'Может выражать отсутствие интереса.'),
    'annoying': ('раздражающий', 'Указывает на раздражение.'),
    'frustrated': ('расстроенный', 'Передаёт неудовлетворённость или разочарование.'),
    'poor': ('плохой, слабый', 'В оценке качества может выражать недовольство.'),
    'broken': ('сломанный', 'Может указывать на проблему или неисправность.'),
    'failed': ('не удалось', 'Описывает неудачный результат.'),
    'not good': ('нехороший', 'Отрицание изменяет положительный смысл слова good.'),
    'not bad': ('неплохой', 'Отрицание смягчает или меняет отрицательную оценку.'),
    'not happy': ('недоволен', 'Отрицание меняет значение слова happy.'),
    'not satisfied': ('недоволен', 'Отсутствие удовлетворения результатом.'),
    'dont like': ('не нравится', 'Отрицание перед like выражает отсутствие одобрения.'),
    'didnt like': ('не понравилось', 'Отрицание перед like указывает на отрицательное впечатление.'),
    'never again': ('больше никогда', 'В отзывах может указывать на нежелание повторять опыт.'),
}
NEGATORS = {'not','no','never','dont','didnt','isnt','wasnt','cant','wont','cannot','doesnt'}

EXAMPLES = [
    ('Қазақша +', 'Казахский', 'Бүгін өте керемет күн!', 'Today is a wonderful day!'),
    ('Русский −', 'Русский', 'Мне не понравилось обслуживание.', 'I did not like the service.'),
    ('English +', 'Английский', 'I love this university!', ''),
    ('한국어 +', 'Корейский', '오늘 정말 행복해요!', 'I am really happy today!'),
]

CSS = '''<style>
:root { --ink:#e8efff; --muted:#a5b4ce; --cyan:#65e8e1; }
.stApp { background: radial-gradient(ellipse at 12% 0%, #17334b 0%, transparent 42%), radial-gradient(ellipse at 95% 15%, #25204b 0%, transparent 40%), #0a1220; color:var(--ink); }
[data-testid="stHeader"] {background:transparent;}
[data-testid="stMainBlockContainer"] {max-width:1240px; padding-top:3rem; padding-bottom:3rem;}
.stApp h1,.stApp h2,.stApp h3 {color:#edf5ff; letter-spacing:-.025em;}
.stApp label p, .stApp [data-testid="stMarkdownContainer"] p {color:#d8e4fb;}
.stApp [data-testid="stExpander"] summary {color:#e8efff;background:#142136;border-radius:8px;}
.stApp [data-testid="stExpander"] {border-color:#34516b;}
.stApp [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {color:inherit;}
[data-testid="stTextArea"] textarea {background:#142136;color:#edf5ff;}
[data-testid="stTextArea"] textarea::placeholder {color:#a5b4ce;}
[data-testid="stCaptionContainer"] {color:#a5b4ce;}
.hero {padding:30px 32px; border:1px solid #34516b; border-radius:24px; background:linear-gradient(115deg,#142b42,#191d39); margin-bottom:1rem;}
.kicker {color:#76e8e0;font-size:.76rem; font-weight:800;letter-spacing:.14em;text-transform:uppercase;}
.hero h1 {margin:9px 0 8px; font-size:clamp(1.9rem,4vw,3.1rem);line-height:1.1;}
.hero p {color:#b5c7df;max-width:780px;line-height:1.55;margin:0;}
.pills {display:flex;gap:9px;flex-wrap:wrap;margin-top:22px;}
.pill {padding:6px 11px;border-radius:20px;border:1px solid #39566e;color:#cfe0f5;background:#132338;font-size:.78rem;}
.result {border:1px solid #3b526d;border-left:5px solid var(--tone);border-radius:18px;background:#132033;padding:21px;margin:5px 0 12px;}
.result .label {font-size:.78rem;color:#a5b4ce;font-weight:600;letter-spacing:.08em;text-transform:uppercase;}
.result .title {font-size:1.65rem;font-weight:800;color:var(--tone);margin:5px 0 9px;line-height:1.25;}
.result .big {font-size:2.4rem;color:#edf5ff;font-weight:800;line-height:1.2;}
.result .small {color:#b4c4db;font-size:.83rem;}
.bar {display:flex;height:11px;border-radius:12px;overflow:hidden;background:#334155;margin:14px 0 8px;}
.bar .pos {background:#45d7ad;} .bar .neg {background:#fa8293;}
.legend {display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:.83rem;color:#c9d5e8;}
.evidence {background:#142136;border:1px solid #2c4058;border-radius:12px;padding:15px 17px;margin:8px 0;}
.evidence .word {font-weight:750;color:#f1f5ff;font-size:1.05rem;overflow-wrap:anywhere;}
.evidence .delta {font-weight:750;color:var(--tone);}
.evidence p {font-size:.89rem;color:#c1cee3;margin:6px 0 0;line-height:1.5;}
.placeholder {padding:36px 22px; border:1px dashed #3b526d; border-radius:18px; text-align:center;color:#a5b4ce;background:#101c2d;}
.stButton>button {border-radius:12px;min-height:42px;font-weight:650;}
.stButton>button[kind="primary"] {background:#53d9d0;border-color:#53d9d0;color:#08252a;}
.stButton>button[kind="primary"]:hover {background:#85f2e7;color:#08252a;}
[data-testid="stTextArea"] textarea {line-height:1.6;}
@media(max-width:700px){.hero{padding:20px;} [data-testid="stMainBlockContainer"]{padding-top:2rem;}}
</style>'''


def translate_message(text, code):
    if code == 'en-GB':
        return text
    if len(text.encode('utf-8')) > 500:
        raise ValueError('Автоперевод принимает до 500 байт UTF-8. Сократите текст или введите перевод вручную.')
    params = urlencode({'q':text, 'langpair':code+'|en-GB', 'mt':'1'})
    with urlopen('https://api.mymemory.translated.net/get?'+params, timeout=15) as response:
        payload = json.load(response)
    translated = html.unescape(str((payload.get('responseData') or {}).get('translatedText') or '')).strip()
    if str(payload.get('responseStatus')) != '200' or payload.get('quotaFinished') or not translated or 'MYMEMORY WARNING' in translated.upper():
        raise RuntimeError('MyMemory не вернул перевод.')
    return translated


def explain(model, english):
    """Measure both directions of influence by removing one to three tokens at a time."""
    words = model.words(english)
    if not words:
        raise ValueError('В тексте нет английских слов для анализа.')
    p = float(model.predict([' '.join(words)])[0])
    spans, variants = [], []
    for n in (1,2,3):
        for i in range(len(words)-n+1):
            remaining = words[:i]+words[i+n:]
            if not remaining:
                continue  # a blank message is not a meaningful counterfactual
            spans.append((i,i+n,' '.join(words[i:i+n])))
            variants.append(' '.join(remaining))
    scores = []
    # Bound peak memory on the free hosting tier.
    for i in range(0,len(variants),24):
        scores.extend(float(x) for x in model.predict(variants[i:i+24]))
    candidates = []
    for (i,j,phrase), after in zip(spans,scores):
        delta = p-after  # positive delta = fragment supported positive score
        if abs(delta) >= .01:
            candidates.append(dict(i=i,j=j,phrase=phrase,after=after,delta=delta))
    def choose(sign):
        pool = sorted((c for c in candidates if c['delta']*sign>0),key=lambda c:-abs(c['delta']))
        selected = []
        for c in pool:
            if any(c['phrase']==r['phrase'] or (c['i']<r['j'] and r['i']<c['j']) for r in selected):
                continue
            selected.append(c)
            if len(selected)==4:
                break
        return selected
    return dict(p=p,positive=choose(1),negative=choose(-1),words=words,
                unknown=sum(w not in model.vocab for w in words))


def linguistic_hint(phrase):
    if phrase in GLOSSARY:
        meaning, reason = GLOSSARY[phrase]
        return f'«{meaning}». {reason}'
    words=phrase.split()
    if any(w in NEGATORS for w in words):
        return 'Фрагмент содержит отрицание, которое может менять смысл соседних слов. Важен полный контекст.'
    # Only give glossary hints for actual constituent words, with a context caveat.
    hints=[]
    for w in words:
        if w in GLOSSARY:
            meaning,reason=GLOSSARY[w]
            hints.append(f'{w} — «{meaning}». {reason}')
    if hints:
        return ' '.join(hints)+' Значение всего выражения зависит от контекста.'
    return 'У фрагмента нет словарной подсказки. Его вклад установлен по изменению прогноза, а не по заранее заданному значению слова.'


def evidence_card(row,p,sign):
    tone='#66e3bb' if sign>0 else '#ff9cad'
    chosen_before=p if sign>0 else 1-p
    chosen_after=row['after'] if sign>0 else 1-row['after']
    chosen='положительного' if sign>0 else 'отрицательного'
    flip=(p>=.5)!=(row['after']>=.5)
    detail=f'Оценка {chosen} класса при удалении: {chosen_before:.1%} → {chosen_after:.1%}.'
    detail += ' Прогноз меняет класс.' if flip else ' Итоговый класс не меняется.'
    hint=linguistic_hint(row['phrase'])
    st.markdown(f'''<div class="evidence" style="--tone:{tone}"><div class="word">{html.escape(row['phrase'])}</div><div class="delta">Вклад: {abs(row['delta'])*100:.1f} п. п.</div><p>{html.escape(detail)}</p><p>{html.escape(hint)}</p></div>''',unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return SentimentModel()


def reset_result():
    st.session_state.pop('analysis',None)


def clear():
    st.session_state.message=''
    st.session_state.manual_translation=''
    st.session_state.example_note=False
    reset_result()


def example(lang,text,manual):
    st.session_state.language=lang
    st.session_state.message=text
    st.session_state.manual_translation=manual
    st.session_state.example_note=bool(manual)
    reset_result()


def edited():
    st.session_state.example_note=False
    reset_result()


def change_message():
    st.session_state.manual_translation=''
    edited()

def change_language():
    change_message()


def render_results(data):
    p=data['details']['p']
    positive=p>=.5
    confidence=max(p,1-p)
    tone='#66e3bb' if positive else '#ff9cad'
    label='Положительное сообщение' if positive else 'Отрицательное сообщение'
    st.markdown(f'''<div class="result" style="--tone:{tone}"><div class="label">Прогноз нейронной сети</div><div class="title">{label}</div><div class="big">{confidence:.1%}</div><div class="small">Оценка уверенности выбранного класса</div><div class="bar"><div class="pos" style="width:{p*100:.6f}%"></div><div class="neg" style="width:{(1-p)*100:.6f}%"></div></div><div class="legend"><span>Положительный · {p:.1%}</span><span>Отрицательный · {1-p:.1%}</span></div></div>''',unsafe_allow_html=True)
    if abs(p-.5)<.10:
        st.warning('Оценки близки: прогноз неустойчив. В модели нет отдельного нейтрального класса.')
    details=data['details']; strong=details['positive'] if positive else details['negative']; opposing=details['negative'] if positive else details['positive']
    st.subheader('Почему получен такой результат?')
    if strong:
        a=strong[0]; after=a['after'] if positive else 1-a['after']
        st.write(f'Наиболее сильный из найденных фрагментов в пользу выбранного класса — «{a["phrase"]}». Без него оценка этого класса меняется с {confidence:.1%} до {after:.1%}.')
        st.write(linguistic_hint(a['phrase']))
    else:
        st.write('Не найден отдельный фрагмент из 1–3 слов, который снижает оценку выбранного класса хотя бы на 1 процентный пункт. Это может быть связано с общим контекстом или коротким текстом.')
    if opposing:
        st.write('Есть также фрагменты, которые склоняют модель к противоположному классу. Это не обязательно ошибка: сообщение может содержать смешанные сигналы.')
    st.caption('Это локальное объяснение поведения модели: оно проверяет удаление фрагментов. Вклады не складываются в общий процент; словарные пояснения являются отдельными языковыми подсказками.')
    with st.expander('Подробный разбор слов и выражений', expanded=True):
        left,right=st.columns(2)
        with left:
            st.markdown('**В пользу положительного класса**')
            if not details['positive']: st.caption('Существенные фрагменты не найдены.')
            for row in details['positive']: evidence_card(row,p,1)
        with right:
            st.markdown('**В пользу отрицательного класса**')
            if not details['negative']: st.caption('Существенные фрагменты не найдены.')
            for row in details['negative']: evidence_card(row,p,-1)
    with st.expander('Английский перевод и технические сведения',expanded=False):
        st.caption(data['source'])
        st.text(data['english'])
        st.write('Токены, фактически поданные модели:')
        st.text(' '.join(details['words']))
        st.write(f'Токенов: {len(details["words"])} из максимальных 50. Неизвестных слов: {details["unknown"]}.')
        if len(details['words'])>=50: st.warning('Модель ограничена первыми 50 токенами.')
        st.caption('Порог классификации 0,5. Уверенность — выход модели, а не гарантия правильности. Сарказм, отрицания и ошибки перевода могут менять результат.')


def main():
    st.set_page_config(page_title='Sentiment140 Studio | ALT University',page_icon='📊',layout='wide')
    st.markdown(CSS,unsafe_allow_html=True)
    st.markdown('''<div class="hero"><div class="kicker">ALT University / Neural networks / 2026</div><h1>Sentiment140 Studio</h1><p>Многоязычный анализ эмоциональной окраски. Узнайте не только результат, но и какие слова изменяют решение нейронной сети.</p><div class="pills"><span class="pill">20 языков ввода</span><span class="pill">CNN · Sentiment140</span><span class="pill">Explainable AI</span></div></div>''',unsafe_allow_html=True)
    st.caption('Учебный проект • Сахыев Бауыржан и Утеген Оразбек')
    if 'message' not in st.session_state: st.session_state.message=''
    if 'language' not in st.session_state: st.session_state.language='Русский'
    if 'manual_translation' not in st.session_state: st.session_state.manual_translation=''
    if 'example_note' not in st.session_state: st.session_state.example_note=False
    st.markdown('**Попробуйте готовый пример**')
    cols=st.columns(4)
    for col,(title,lang,txt,manual) in zip(cols,EXAMPLES):
        col.button(title,on_click=example,args=(lang,txt,manual),use_container_width=True)
    left,right=st.columns([1,1.15],gap='large')
    with left:
        st.subheader('01 / Ввод сообщения')
        lang=st.selectbox('Язык сообщения',list(LANGUAGES),key='language',on_change=change_language)
        text=st.text_area('Текст для анализа',key='message',height=180,max_chars=2000,placeholder='Напишите сообщение…',on_change=change_message)
        manual=''
        if lang!='Английский':
            manual=st.text_area('Английский перевод (необязательно)',key='manual_translation',height=90,max_chars=2000,on_change=edited,help='Если переводчик не работает, вставьте собственный перевод. Он будет использован вместо автоматического.')
            if st.session_state.example_note: st.caption('Для этого примера подставлен готовый английский перевод; внешний сервис не нужен.')
            st.caption('При автоматическом переводе текст отправляется сервису MyMemory. Не вводите личные и конфиденциальные данные. Автоперевод имеет лимиты; ручной перевод работает без него.')
        else:
            st.caption('Английский текст анализируется напрямую, без внешнего переводчика.')
        a,b=st.columns([2,1])
        submit=a.button('Анализировать',type='primary',use_container_width=True)
        b.button('Очистить',on_click=clear,use_container_width=True)
        with st.expander('Как устроен анализ?'):
            st.write('Ввод → английский перевод при необходимости → токенизация → CNN → оценка двух классов → повторные прогнозы после удаления отдельных фрагментов.')
            st.caption('Точность исходного классификатора на английской тестовой выборке: 78,90%. Для переводов и других языков точность отдельно не измерялась.')
    with right:
        st.subheader('02 / Результаты анализа')
        if submit:
            reset_result()
            if not text.strip():
                st.warning('Введите сообщение.')
            else:
                try:
                    with st.spinner('Анализируем сообщение и вклад слов…'):
                        if lang=='Английский': english=text.strip(); source='Исходный английский текст'
                        elif manual.strip(): english=manual.strip(); source='Готовый перевод примера' if st.session_state.example_note else 'Ручной английский перевод'
                        else: english=translate_message(text.strip(),LANGUAGES[lang]); source='Автоматический перевод MyMemory'
                        details=explain(load_model(),english)
                    st.session_state.analysis={'english':english,'source':source,'details':details}
                except ValueError as e:
                    st.warning(str(e))
                except Exception as e:
                    st.warning('Не удалось завершить анализ. Если проблема в переводе, вставьте английский перевод вручную. Если ошибка сохраняется на английском, проверьте файлы модели.')
                    st.caption('Тип ошибки: '+type(e).__name__)
        if 'analysis' in st.session_state:
            render_results(st.session_state.analysis)
        else:
            st.markdown('<div class="placeholder">Введите сообщение и нажмите «Анализировать».<br><br>Здесь появится эмоциональная оценка, сравнение классов и объяснение по словам.</div>',unsafe_allow_html=True)
    st.divider()
    st.caption('Sentiment140 Studio · учебная демонстрация. Бинарная классификация текста, а не оценка личности автора. Качество перевода зависит от внешнего сервиса; прогнозы могут быть ошибочными.')

if __name__=='__main__':
    main()
