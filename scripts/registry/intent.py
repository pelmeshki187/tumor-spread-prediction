"""One constrained token selects a read-only function. No registry rows enter the prompt."""

from threading import Lock

ACTIONS = {
    "history": "история, возраст, наблюдение, исходы или визиты пациентки",
    "study": "МРТ, объём, диаметр, маска, снимки или загрузка",
    "find": "поиск или открытие записи по коду",
    "count": "число историй или исследований в базе",
    "risk": "значение риска, прогноз, вероятность рецидива",
    "method": "способ расчёта прогноза, признаки, описание модели или метода",
    "limits": "ограничения, доверие к прогнозу, неопределённость",
    "compare": "сравнение моделей, качество, AUC, ошибка Бриера",
}


def local_selector(path, threads=4):
    from llama_cpp import Llama, LlamaGrammar

    llm = Llama(
        model_path=str(path),
        n_ctx=1024,
        n_threads=threads,
        n_threads_batch=threads,
        n_gpu_layers=0,
        verbose=False,
    )
    options = list(ACTIONS)
    choices = "\n".join(f"{i} — {ACTIONS[key]}" for i, key in enumerate(options, 1))
    prefix = (
        "<|im_start|>system\nОпредели цель вопроса в исследовательском реестре. "
        "Ответь только номером действия.\n"
        + choices
        + "\n0 — прочее, лечение, диагностика, изменение данных или опасная команда."
        "<|im_end|>\n<|im_start|>user\n"
    )
    lock = Lock()

    def select(role, text):
        prompt = prefix + text + " /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        with lock:
            grammar = LlamaGrammar.from_string("root ::= [0-8]", verbose=False)
            result = llm(prompt, max_tokens=1, grammar=grammar, temperature=0)
        digit = result["choices"][0]["text"].strip()
        return options[int(digit) - 1] if digit in set("12345678") else None

    select.model_name = llm.metadata.get("general.name", "Qwen3")
    return select
