# Asystent po kodzie

Odpowiada na pytania o moje projekty na podstawie ich kodu. Przy każdej informacji podaje odnośnik do pliku i wierszy na GitHubie.

## Uruchomienie

Potrzebne są Python 3.11 lub nowszy, Git i klucz OpenAI.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # i wpisz w nim klucz
.venv\Scripts\python -m assistant.index
.venv\Scripts\python -m assistant.server
```

Strona działa pod adresem http://127.0.0.1:8200. Działający serwer sam pobiera nowy kod co 24 godziny (`refresh` w `config.toml`).

## Serwer

Usługa działa w kontenerze obok portfolio, na porcie 8200 dostępnym tylko z samego serwera. Caddy przekazuje jej adresy `/asystent/*`. Klucz jest w pliku `.env`, a indeks i licznik w woluminie `data`.

```bash
cd /opt/code-assistant && git pull && docker compose up -d --build    # nowa wersja
docker compose logs -f                                                # co się dzieje
docker compose exec assistant python -m assistant.index && docker compose restart    # nowy kod od razu
```

## Jak to działa

1. **Pobieranie** (`repositories.py`): czyta tylko pliki zapisane w Gicie, z repozytoriów wymienionych w `config.toml`. Repozytoria, które nie są publiczne, pomija.
2. **Cięcie** (`chunks.py`): całe funkcje, klasy i sekcje, z numerami wierszy. Krótkie metody tej samej klasy są razem.
3. **Wyszukiwanie** (`search.py`): po znaczeniu (embeddingi) i po dokładnych słowach (BM25). Obie listy łączy reciprocal rank fusion.
4. **Odpowiedź** (`agent.py`): model zna krótkie opisy projektów z `config.toml` i sam decyduje, czego szukać i który plik otworzyć. Podaje numery źródeł, a adresy dodaje program, więc model nie może zmyślić odnośnika.

Limity pytań i wydatków są w `config.toml`, a licznik w `data/usage.db`. Kod trafia do OpenAI razem z pytaniem, dlatego lista powinna zawierać tylko publiczne repozytoria.

## Sprawdzanie

```powershell
.venv\Scripts\python -m pytest                  # bez klucza
.venv\Scripts\python -m evaluation.retrieval    # bez klucza, samo wyszukiwanie
.venv\Scripts\python -m evaluation.answers      # z kluczem, 17 prawdziwych odpowiedzi
```

Wyszukiwanie na 12 pytaniach, liczba pytań z właściwym plikiem wśród 8 wyników (bez 3 pytań o `music-rag-assistant`, które nie było wtedy publiczne):

| Sposób | Trafienia | MRR |
|---|---|---|
| tylko znaczenie | 12/12 | 0,67 |
| tylko słowa | 12/12 | 0,67 |
| razem | 12/12 | 0,72 |

Zapytania do tego pomiaru są wpisane ręcznie w `evaluation/questions.json`, a nie ułożone przez model.
