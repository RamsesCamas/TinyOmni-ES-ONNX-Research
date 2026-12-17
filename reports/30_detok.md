# Pruebas del detokenizador de reference.py contra tokenizers

- Ids sueltos 0..248076: 248077/248077 decodifican igual que tokenizers
- Secuencias: 2000/2000 con decode idéntico al texto original y a tokenizers
- Streaming con Utf8Stream: 2000/2000 reconstruyen el texto sin caracteres partidos
- golden/detok_cases.json: 11 casos; 2 incluyen tokens que no son UTF-8 válido por sí solos
