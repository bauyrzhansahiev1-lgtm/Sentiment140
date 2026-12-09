import streamlit as st
from deep_translator import GoogleTranslator
from engine import SentimentModel

st.set_page_config(page_title='Sentiment140 | ALT University', page_icon='💬')

LANGUAGES = {'Казахский':'kk','Русский':'ru','Английский':'en','Турецкий':'tr','Узбекский':'uz','Кыргызский':'ky','Китайский':'zh-CN','Японский':'ja','Корейский':'ko','Немецкий':'de','Французский':'fr','Итальянский':'it','Испанский':'es','Арабский':'ar','Хинди':'hi','Украинский':'uk','Португальский':'pt','Тайский':'th','Вьетнамский':'vi','Индонезийский':'id'}

@st.cache_resource
def load_model():
    return SentimentModel()

st.title('Анализ эмоциональной окраски текста')
st.caption('ALT University • Сахыев Бауыржан и Утеген Оразбек • Sentiment140')
st.write('Нейронная сеть классифицирует сообщение как положительное или отрицательное и показывает слова, влияющие на прогноз.')
st.caption('При выборе языка, кроме английского, текст передаётся внешнему сервису Google Translate через неофициальную библиотеку. Не вводите личные или конфиденциальные данные.')

if 'message' not in st.session_state:
    st.session_state.message = ''
if 'language' not in st.session_state:
    st.session_state.language = 'Русский'

def clear():
    st.session_state.message = ''

def example(lang, text):
    st.session_state.language = lang
    st.session_state.message = text

cols = st.columns(3)
cols[0].button('Казахский пример', on_click=example, args=('Казахский', 'Бүгін өте керемет күн!'))
cols[1].button('Русский пример', on_click=example, args=('Русский', 'Мне не понравилось обслуживание.'))
cols[2].button('English example', on_click=example, args=('Английский', 'I love this university!'))
lang = st.selectbox('Язык сообщения', list(LANGUAGES), key='language')
text = st.text_area('Введите сообщение', key='message', max_chars=2000, height=140)
a, b = st.columns(2)
submit = a.button('Анализировать', type='primary')
b.button('Очистить', on_click=clear)

if submit:
    if not text.strip():
        st.warning('Введите сообщение.')
    else:
        try:
            with st.spinner('Анализ сообщения…'):
                english = text if LANGUAGES[lang] == 'en' else GoogleTranslator(source=LANGUAGES[lang], target='en').translate(text)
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
            st.warning('Не удалось выполнить анализ. Проверьте выбранный язык, попробуйте ещё раз или введите текст на английском.')
            st.caption(type(e).__name__)

st.divider()
st.caption('Бинарная классификация; нейтрального класса нет. Уверенность не гарантирует правильность. Качество переведённых текстов отдельно не измерено.')
