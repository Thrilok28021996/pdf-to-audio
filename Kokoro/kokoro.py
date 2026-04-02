"""Kokoro TTS text processing and generation module."""
import re
import time

import phonemizer
import torch


def split_num(num):
    """Process numbers, years, and times for TTS."""
    num = num.group()
    if '.' in num:
        return num
    elif ':' in num:
        h, m = [int(n) for n in num.split(':')]
        if m == 0:
            return f"{h} o'clock"
        elif m < 10:
            return f'{h} oh {m}'
        return f'{h} {m}'
    year = int(num[:4])
    if year < 1100 or year % 1000 < 10:
        return num
    left, right = num[:2], int(num[2:4])
    s = 's' if num.endswith('s') else ''
    if 100 <= year % 1000 <= 999:
        if right == 0:
            return f'{left} hundred{s}'
        elif right < 10:
            return f'{left} oh {right}{s}'
    return f'{left} {right}{s}'


def flip_money(m):
    """Convert monetary values to spoken form."""
    m = m.group()
    bill = 'dollar' if m[0] == '$' else 'pound'
    if m[-1].isalpha():
        return f'{m[1:]} {bill}s'
    elif '.' not in m:
        s = '' if m[1:] == '1' else 's'
        return f'{m[1:]} {bill}{s}'
    b, c = m[1:].split('.')
    s = '' if b == '1' else 's'
    c = int(c.ljust(2, '0'))
    coins = f"cent{'' if c == 1 else 's'}" if m[0] == '$' else ('penny' if c == 1 else 'pence')
    return f'{b} {bill}{s} and {c} {coins}'


def point_num(num):
    """Convert decimal numbers to spoken form."""
    a, b = num.group().split('.')
    return ' point '.join([a, ' '.join(b)])


def normalize_text(text):
    """Normalize text for TTS processing."""
    text = text.replace(chr(8216), "'").replace(chr(8217), "'")
    text = text.replace('«', chr(8220)).replace('»', chr(8221))
    text = text.replace(chr(8220), '"').replace(chr(8221), '"')
    text = text.replace('(', ',').replace(')', ',')
    text = text.replace(';', '.')
    text = text.replace('—', ' ,')
    text = text.replace('!', '.')
    for a, b in zip('、。！，：；？', ',.!,:;?'):
        text = text.replace(a, b + ' ')
    text = re.sub(r'[^\S \n]', ' ', text)
    text = re.sub(r'  +', ' ', text)
    text = re.sub(r'(?<=\n) +(?=\n)', '', text)
    text = re.sub(r'\bD[Rr]\.(?= [A-Z])', 'Doctor', text)
    text = re.sub(r'\b(?:Mr\.|MR\.(?= [A-Z]))', 'Mister', text)
    text = re.sub(r'\b(?:Ms\.|MS\.(?= [A-Z]))', 'Miss', text)
    text = re.sub(r'\b(?:Mrs\.|MRS\.(?= [A-Z]))', 'Mrs', text)
    text = re.sub(r'\betc\.(?! [A-Z])', 'etc', text)
    text = re.sub(r'(?i)\b(y)eah?\b', r"\1e'a", text)
    text = re.sub(
        r'\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)',
        split_num,
        text
    )
    text = re.sub(r'(?<=\d),(?=\d)', '', text)
    text = re.sub(
        r'(?i)[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b',
        flip_money,
        text
    )
    text = re.sub(r'\d*\.\d+', point_num, text)
    text = re.sub(r'(?<=\d)-(?=\d)', ' to ', text)
    text = re.sub(r'(?<=\d)S', ' S', text)
    text = re.sub(r"(?<=[BCDFGHJ-NP-TV-Z])'?s\b", "'S", text)
    text = re.sub(r"(?<=X')S\b", 's', text)
    text = re.sub(r'(?:[A-Za-z]\.){2,} [a-z]', lambda m: m.group().replace('.', '-'), text)
    text = re.sub(r'(?i)(?<=[A-Z])\.(?=[A-Z])', '-', text)
    return text.strip()


def chunk_text(text, lang, max_tokens=510):
    """Split text into chunks at punctuation boundaries."""
    phonemized_text = phonemize(text, lang)
    tokenized_text = tokenize(phonemized_text)

    chunks = []
    start = 0

    while start < len(tokenized_text):
        end = min(start + max_tokens, len(tokenized_text))

        best_punctuation_pos = -1
        for pos in range(start, end):
            if phonemized_text[pos] in ".,!?":
                best_punctuation_pos = pos

        if best_punctuation_pos != -1:
            chunk_end = best_punctuation_pos + 1
        else:
            chunk_end = end

        chunks.append((
            phonemized_text[start:chunk_end],
            tokenized_text[start:chunk_end]
        ))

        start = chunk_end

    return chunks


def tokens_to_text(tokens):
    """Reconstruct text from a list of token IDs using the global VOCAB."""
    reverse_dict = {v: k for k, v in VOCAB.items()}
    return ''.join(reverse_dict[t] for t in tokens if t in reverse_dict)


def chunk_text_by_lines(
    text,
    lang,
    max_tokens=510,
    cancellation_flag=None
):
    """
    Split text by lines and chunk based on token limits.

    Ensures each chunk is <= max_tokens by:
    1. Splitting text into lines
    2. Phonemizing and tokenizing each line
    3. Breaking large lines into sub-chunks if needed
    4. Accumulating lines into chunks when possible

    Args:
        text: Input text to chunk
        lang: Language code for phonemization
        max_tokens: Maximum tokens per chunk
        cancellation_flag: Optional callback to cancel processing

    Returns:
        List of (chunk_text, chunk_tokens) tuples
    """
    lines = text.split('\n')
    chunks = []
    current_chunk_tokens = []
    current_chunk_size = 0

    for raw_line in lines:
        if cancellation_flag and cancellation_flag():
            break

        line = raw_line.strip()
        if not line:
            continue

        phonemized_line = phonemize(line, lang)
        line_tokens = tokenize(phonemized_line)

        idx = 0
        while idx < len(line_tokens):
            if cancellation_flag and cancellation_flag():
                break

            remaining = len(line_tokens) - idx
            sub_chunk_size = min(remaining, max_tokens)
            sub_chunk = line_tokens[idx : idx + sub_chunk_size]
            idx += sub_chunk_size

            if current_chunk_size + len(sub_chunk) <= max_tokens:
                current_chunk_tokens.extend(sub_chunk)
                current_chunk_size += len(sub_chunk)
            else:
                if current_chunk_tokens:
                    chunk_text_reconstructed = tokens_to_text(current_chunk_tokens)
                    chunks.append((chunk_text_reconstructed, current_chunk_tokens))

                current_chunk_tokens = sub_chunk
                current_chunk_size = len(sub_chunk)

            if current_chunk_size == max_tokens:
                chunk_text_reconstructed = tokens_to_text(current_chunk_tokens)
                chunks.append((chunk_text_reconstructed, current_chunk_tokens))
                current_chunk_tokens = []
                current_chunk_size = 0

        if cancellation_flag and cancellation_flag():
            break

    if current_chunk_tokens and (not cancellation_flag or not cancellation_flag()):
        chunk_text_reconstructed = tokens_to_text(current_chunk_tokens)
        chunks.append((chunk_text_reconstructed, current_chunk_tokens))

    return chunks


def get_vocab():
    """Build vocabulary for phoneme tokenization."""
    _pad = "$"
    _punctuation = ';:,.!?¡¿—…"«»"" '
    _letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    _letters_ipa = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
    symbols = [_pad] + list(_punctuation) + list(_letters) + list(_letters_ipa)
    dicts = {}
    for i in range(len((symbols))):
        dicts[symbols[i]] = i
    return dicts


VOCAB = get_vocab()


def tokenize(ps):
    """Convert phoneme string to token IDs."""
    return [i for i in map(VOCAB.get, ps) if i is not None]


phonemizers = dict(
    a=phonemizer.backend.EspeakBackend(language='en-us', preserve_punctuation=True, punctuation_marks=".,!?", with_stress=True),
    b=phonemizer.backend.EspeakBackend(language='en-gb', preserve_punctuation=True, punctuation_marks=".,!?", with_stress=True),
)


def phonemize(text, lang, norm=True):
    """Convert text to phonemes using espeak backend."""
    if norm:
        text = normalize_text(text)
    ps = phonemizers[lang].phonemize([text])
    ps = ps[0] if ps else ''

    ps = ps.replace('kəkˈoːɹoʊ', 'kˈoʊkəɹoʊ').replace('kəkˈɔːɹəʊ', 'kˈəʊkəɹəʊ')
    ps = ps.replace('ʲ', 'j').replace('r', 'ɹ').replace('x', 'k').replace('ɬ', 'l')
    ps = re.sub(r'(?<=[a-zɹː])(?=hˈʌndɹɪd)', ' ', ps)
    ps = re.sub(r' z(?=[;:,.!?¡¿—…"«»"" ]|$)', 'z', ps)
    if lang == 'a':
        ps = re.sub(r'(?<=nˈaɪn)ti(?!ː)', 'di', ps)
    ps = ''.join(filter(lambda p: p in VOCAB, ps))
    return ps.strip()


def length_to_mask(lengths):
    """Convert lengths tensor to mask tensor."""
    mask = torch.arange(lengths.max()).unsqueeze(0).expand(lengths.shape[0], -1).type_as(lengths)
    mask = torch.gt(mask+1, lengths.unsqueeze(1))
    return mask


@torch.no_grad()
def forward(model, tokens, ref_s, speed):
    """Forward pass through Kokoro model."""
    device = ref_s.device
    tokens = torch.LongTensor([[0, *tokens, 0]]).to(device)
    input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
    text_mask = length_to_mask(input_lengths).to(device)
    bert_dur = model.bert(tokens, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    x, _ = model.predictor.lstm(d)
    duration = model.predictor.duration_proj(x)
    duration = torch.sigmoid(duration).sum(axis=-1) / speed
    pred_dur = torch.round(duration).clamp(min=1).long()
    pred_aln_trg = torch.zeros(input_lengths, pred_dur.sum().item())
    c_frame = 0
    for i in range(pred_aln_trg.size(0)):
        pred_aln_trg[i, c_frame:c_frame + pred_dur[0,i].item()] = 1
        c_frame += pred_dur[0,i].item()
    en = d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0).to(device)
    F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
    t_en = model.text_encoder(tokens, input_lengths, text_mask)
    asr = t_en @ pred_aln_trg.unsqueeze(0).to(device)
    return model.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze().cpu().numpy()


def generate(
    model,
    text,
    voicepack,
    lang='a',
    speed=1,
    max_tokens=510,
    progress_callback=None,
    cancellation_flag=None
):
    """
    Generate audio from text using Kokoro model.

    Args:
        model: Kokoro model
        text: Input text to synthesize
        voicepack: Voice embedding pack
        lang: Language code ('a' for American, 'b' for British)
        speed: Speed multiplier
        max_tokens: Maximum tokens per chunk
        progress_callback: Optional callback for progress updates
        cancellation_flag: Optional callback to cancel generation

    Returns:
        Tuple of (audio_output, phonemes_output)
    """
    chunks = chunk_text_by_lines(text, lang, max_tokens=max_tokens, cancellation_flag=cancellation_flag)
    audio_output = []
    phonemes_output = []

    for i, (chunk_text, chunk_tokens) in enumerate(chunks, 1):
        if cancellation_flag and cancellation_flag():
            break

        chunk_start_time = time.time()
        ref_s = voicepack[len(chunk_tokens)]
        out = forward(model, chunk_tokens, ref_s, speed)
        chunk_end_time = time.time()
        chunk_duration = chunk_end_time - chunk_start_time

        if progress_callback:
            progress_callback(len(chunk_text), chunk_duration)

        phonemes_output.append(chunk_text)
        audio_output.append(out)

    return audio_output, phonemes_output
