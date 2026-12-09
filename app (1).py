import streamlit as st
import json
import html
from urllib.parse import urlencode
from urllib.request import urlopen
from engine import SentimentModel

st.set_page_config(page_title='Sentiment140 | ALT University', page_icon='💬')

LANGUAGES = {'Казахский':'kk','Русский':'ru','Английский':'en','Турецкий':'tr','Узбекский':'uz','Кыргызский':'ky','Китайский':'zh-CN','Японский':'ja','Корейский':'ko','Немецкий':'de','Французский':'fr','Итальянский':'it','Испанский':'es','Арабский':'ar','Хинди':'hi','Украинский':'uk','Португальский':'pt','Тайский':'th','Вьетнамский':'vi','Индонезийский':'id'}

# MyMemory accepts short UTF-8 segments (up to 500 bytes).
MM_CODES = {'kk':'kk-KZ','ru':'ru-RU','tr':'tr-TR','uz':'uz-UZ','ky':'ky-KG','zh-CN':'zh-CN','ja':'ja-JP','ko':'ko-KR','de':'de-DE','fr':'fr-FR','it':'it-IT','es':'es-ES','ar':'ar-SA','hi':'hi-IN','uk':'uk-UA','pt':'pt-PT','th':'th-TH','vi':'vi-VN','id':'id-ID'}

def translate_message(text, code):
    if code == 'en':
        return text
    if len(text.encode('utf-8')) > 500:
        raise ValueError('Для автоматического перевода сократите сообщение до 500 байт UTF-8 или введите перевод вручную.')
    params = urlencode({'q': text, 'langpair': MM_CODES[code] + '|en-GB', 'mt': '1'})
    with urlopen('https://api.mymemory.translated.net/get?' + params, timeout=15) as response:
        payload = json.load(response)
    translated = html.unescape(str((payload.get('responseData') or {}).get('translatedText') or '')).strip()
    if str(payload.get('responseStatus')) != '200' or payload.get('quotaFinished') or not translated or 'MYMEMORY WARNING' in translated.upper():
        raise RuntimeError('Сервис перевода не вернул результат.')
    return translated

@st.cache_resource
def load_model():
    return SentimentModel()

st.title('Анализ эмоциональной окраски текста')
st.caption('ALT University • Сахыев Бауыржан и Утеген Оразбек • Sentiment140')
st.write('Нейронная сеть классифицирует сообщение как положительное или отрицательное и показывает слова, влияющие на прогноз.')
st.caption('Для автоматического перевода неанглийский текст отправляется внешнему сервису MyMemory. У сервиса есть лимиты; поддержка языковых пар зависит от сервиса. Не вводите личные или конфиденциальные данные. Ручной перевод не отправляется наружу.')

if 'message' not in st.session_state:
    st.session_state.message = ''
if 'language' not in st.session_state:
    st.session_state.language = 'Русский'

def clear():
    st.session_state.message = ''
    st.session_state.manual_translation = ''

def example(lang, text):
    st.session_state.language = lang
    st.session_state.message = text
    st.session_state.manual_translation = ''

cols = st.columns(3)
cols[0].button('Казахский пример', on_click=example, args=('Казахский', 'Бүгін өте керемет күн!'))
cols[1].button('Русский пример', on_click=example, args=('Русский', 'Мне не понравилось обслуживание.'))
cols[2].button('English example', on_click=example, args=('Английский', 'I love this university!'))
lang = st.selectbox('Язык сообщения', list(LANGUAGES), key='language')
text = st.text_area('Введите сообщение', key='message', max_chars=2000, height=140)
manual = st.text_area('Перевод на английский (необязательно)', key='manual_translation', max_chars=2000, height=80, help='Если автоматический перевод недоступен, введите английский перевод здесь.') if LANGUAGES[lang] != 'en' else ''
a, b = st.columns(2)
submit = a.button('Анализировать', type='primary')
b.button('Очистить', on_click=clear)

if submit:
    if not text.strip():
        st.warning('Введите сообщение.')
    else:
        try:
            with st.spinner('Анализ сообщения…'):
                english = manual.strip() or translate_message(text.strip(), LANGUAGES[lang])
                if not english:
                    raise ValueError('Перевод не получен.')
                model = load_model()
                positive, confidence, fragments = model.analyze(english)
            if positive:
                st.success('Положительное сообщение')
            else:
                st.error('Отрицательное сообщение')
            st.metric('Оценка уверенности модели', f'{confidence:.2%}')
            st.progress(float(confidence))
            st.subheader('Почему получен такой результат?')
            if fragments:
                st.write('Удаление каждого из этих фрагментов уменьшает оценку выбранного класса:')
                for fragment, delta in fragments:
                    st.text(f'{fragment}: −{delta*100:.1f} п. п.')
                st.caption('Фрагменты относятся к английскому тексту. Это оценка влияния на прогноз, а не доказательство смысла сообщения.')
            else:
                st.write('Не выявлено отдельных фрагментов с существенным влиянием на прогноз.')
            st.subheader('Текст для модели (английский)')
            st.text(english)
            if len(model.words(english)) >= 50:
                st.caption('Модель анализирует не более 50 токенов.')
        except Exception as e:
            st.warning('Не удалось выполнить анализ. Если переводчик недоступен, введите английский перевод в дополнительное поле или выберите английский язык. Для автоматического перевода используйте короткое сообщение (до 500 байт UTF-8).')
            st.caption(type(e).__name__)

st.divider()
st.caption('Бинарная классификация; нейтрального класса нет. Уверенность не гарантирует правильность. Качество переведённых текстов отдельно не измерено.')
