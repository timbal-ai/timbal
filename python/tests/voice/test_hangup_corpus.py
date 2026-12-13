"""Every caller line the hangup classifier was reviewed against, labelled.

A change to ``_hangup_utterance_kind`` or ``_caller_ends_call`` is checked against all of it: English,
Spanish and Catalan goodbyes, sentences that use the same words, retracts, questions, partials. ``# was``
marks a line whose label changed on purpose from the classifier this table was first written for (43552c7f).
``KNOWN_GAPS`` are lines labelled wrong today, with the label they should have.
"""

from __future__ import annotations

import pytest
from timbal.voice.session import _caller_ends_call, _hangup_utterance_kind

# (caller line, ``_hangup_utterance_kind``, ``_caller_ends_call``)
CORPUS = [
    # English goodbyes
    ("Bye.", "goodbye", True),
    ("Bye!", "goodbye", True),
    ("Okay, bye.", "goodbye", True),
    ("Thanks, bye.", "goodbye", True),
    ("Thank you so much, bye.", "goodbye", True),
    ("Thanks a lot. Bye.", "goodbye", True),
    ("Great, thanks a lot. Bye.", "goodbye", True),
    ("Goodbye.", "goodbye", True),
    ("Alright, goodbye.", "goodbye", True),
    ("Bye bye.", "goodbye", True),
    ("See you.", "goodbye", True),
    ("See you later.", "goodbye", True),  # was: retract, False
    ("Thanks, see you later.", "goodbye", True),  # was: retract, False
    ("Thank you, see you later.", "goodbye", True),  # was: retract, False
    ("Thanks so much, see you later.", "goodbye", True),  # was: retract, False
    ("Thank you very much, see you tomorrow.", "goodbye", True),  # was: retract, False
    ("Thanks a lot see you later", "goodbye", True),  # was: retract, False
    ("Okay see you later", "goodbye", True),  # was: retract, False
    ("Alright, see you then.", "goodbye", True),  # was: retract, False
    ("See you on Monday.", "goodbye", True),  # was: retract, False
    ("See you Monday.", "goodbye", True),  # was: retract, False
    ("See you next week.", "goodbye", True),  # was: retract, False
    ("Talk to you later.", "goodbye", True),  # was: retract, False
    ("Talk to you soon.", "goodbye", True),  # was: retract, False
    ("Thanks, talk to you later.", "goodbye", True),  # was: retract, False
    ("Thanks, talk soon.", "goodbye", True),  # was: retract, False
    ("Talk soon.", "goodbye", True),  # was: retract, False
    ("Talk later.", "goodbye", True),
    ("Speak to you soon.", "goodbye", True),  # was: retract, False
    ("Catch you later.", "goodbye", True),  # was: retract, False
    ("Have a good day, see you.", "goodbye", True),
    ("Have a nice day, bye.", "goodbye", True),
    ("Have a great weekend, see you Monday.", "goodbye", True),  # was: retract, False
    ("Take care, bye.", "goodbye", True),
    ("Take care, see you.", "goodbye", True),
    ("Cheers, bye.", "goodbye", True),
    ("Cheers.", "retract", False),
    ("That's all, thanks. Bye.", "goodbye", True),
    ("That's all, thank you.", "retract", False),
    ("That's everything, see you later.", "goodbye", True),  # was: retract, False
    ("Perfect, see you tomorrow.", "goodbye", True),  # was: retract, False
    ("Great, see you soon.", "goodbye", True),  # was: retract, False
    ("Awesome, talk to you later.", "goodbye", True),  # was: retract, False
    ("I'll see you tomorrow.", "goodbye", True),  # was: retract, False
    ("I'll talk to you later.", "goodbye", True),  # was: retract, False
    ("See you later, thanks.", "goodbye", True),  # was: retract, False
    ("Bye, thanks.", "goodbye", True),
    ("Bye, thank you.", "goodbye", True),
    ("Okay thanks see you", "goodbye", True),
    ("Thanks again, see you.", "goodbye", True),
    ("Thank you for your help, see you later.", "goodbye", True),  # was: retract, False
    ("Thanks for your help, bye.", "goodbye", True),
    ("Thanks for everything, see you.", "goodbye", True),
    ("Thanks for calling, bye.", "goodbye", True),
    ("Thank you for all your help. See you later.", "goodbye", True),  # was: retract, False
    ("Appreciate it, see you later.", "goodbye", True),  # was: retract, False
    ("I appreciate it, bye.", "goodbye", True),
    ("Nice talking to you, bye.", "goodbye", True),
    ("Nice talking to you, see you later.", "goodbye", True),  # was: retract, False
    ("It was nice talking to you, see you.", "goodbye", True),
    ("Good night, see you tomorrow.", "goodbye", True),  # was: retract, False
    ("Later.", "retract", False),
    ("See ya.", "goodbye", True),
    ("See ya later.", "goodbye", True),  # was: retract, False
    ("Okay then, bye.", "goodbye", True),
    ("Alright then, see you.", "goodbye", True),
    # English: sentences, retracts, questions
    ("I want to see you later.", "retract", False),
    ("Nice to see you.", "retract", False),  # was: goodbye, True
    ("Nice to see you again.", "retract", False),
    ("Good to see you.", "retract", False),  # was: goodbye, True
    ("The doctor will see you tomorrow.", "retract", False),
    ("Can I see you later?", "retract", False),
    ("When can I see you?", "retract", False),
    ("See you later?", "retract", False),
    ("I'll see you later, right?", "retract", False),
    ("Will I see you tomorrow?", "retract", False),
    ("Do you want to talk later?", "retract", False),
    ("I need to talk to you later about the bill.", "retract", False),
    ("I'll talk to you later about it.", "retract", False),
    ("Wait.", "retract", False),
    ("Wait, one more thing.", "retract", False),
    ("Bye, wait.", "retract", False),
    ("Actually, I need one more thing.", "retract", False),
    ("Actually I need one more thing.", "retract", False),
    ("Actually, wait.", "retract", False),
    ("Actually no, I have another question.", "retract", False),
    ("Oh actually, one more question.", "retract", False),
    ("That's actually all, bye.", "goodbye", True),  # was: retract, False
    ("That's actually all.", "retract", False),
    ("Actually that's all, bye.", "goodbye", True),  # was: retract, False
    ("Actually, that's all. Bye.", "goodbye", True),  # was: retract, False
    ("Stop.", "retract", False),
    ("Ok, stop.", "retract", False),
    ("Please stop.", "retract", False),
    ("Please stop, goodbye.", "retract", False),
    ("No, stop talking. Bye.", "retract", False),
    ("Stop now, goodbye.", "retract", False),
    ("Don't hang up, goodbye.", "retract", False),
    ("There's one… more question. Bye.", "retract", False),
    ("Not one more thing. Bye.", "goodbye", True),
    ("Stop, I have a question.", "retract", False),
    ("I'll stop by tomorrow, bye.", "goodbye", True),  # was: retract, False
    ("Don't hang up.", "retract", False),
    ("Hold on.", "retract", False),
    ("Not yet.", "retract", False),
    ("Hang on.", "retract", False),
    ("Hang on a second.", "retract", False),
    ("One sec.", "retract", False),
    ("Just a second.", "retract", False),
    ("Before you go, can you tell me my balance?", "retract", False),
    ("No, that's all. Bye.", "goodbye", True),
    ("No, nothing else. Bye.", "goodbye", True),
    ("No thanks, bye.", "goodbye", True),
    ("No, thank you. Bye.", "goodbye", True),
    ("No.", "retract", False),
    ("Nope, that's all, bye.", "goodbye", True),
    ("Yes, actually there is something else.", "retract", False),
    ("Oh, one more thing.", "retract", False),
    ("Sorry, one more thing.", "retract", False),
    ("One more question.", "retract", False),
    ("I have another question.", "retract", False),
    ("I have one more question.", "retract", False),
    ("There's something else.", "retract", False),
    ("And another thing.", "retract", False),
    ("Oh wait, what about my refund?", "retract", False),
    ("What?", "retract", False),
    ("Sorry?", "retract", False),
    ("Pardon?", "retract", False),
    ("Hello?", "retract", False),
    ("Um, bye.", "goodbye", True),
    ("Uh, okay, bye.", "goodbye", True),
    ("Oh, okay, bye.", "goodbye", True),
    ("Okay, thanks, bye, wait.", "retract", False),
    ("Okay, but wait.", "retract", False),
    ("But I still need help.", "retract", False),
    ("Thanks, but I still need to change my address.", "retract", False),
    ("I still need to change my address.", "retract", False),
    ("Okay great. And can you also email me?", "retract", False),
    ("Bye, see you later.", "goodbye", True),  # was: retract, False
    ("Bye, see you.", "goodbye", True),
    ("Can you hang up?", "retract", True),
    ("Please hang up.", "goodbye", True),
    ("Hang up.", "goodbye", True),
    ("Ok you can hang up now.", "retract", True),
    # Spanish
    ("Adiós.", "goodbye", True),
    ("Vale, adiós.", "goodbye", True),
    ("Gracias, adiós.", "goodbye", True),
    ("Muchas gracias, adiós.", "goodbye", True),
    ("Perfecto, muchas gracias. Adiós.", "goodbye", True),
    ("Eso era todo, gracias. Hasta luego.", "goodbye", True),
    ("Hasta luego.", "goodbye", True),
    ("Hasta luego, gracias.", "goodbye", True),
    ("Gracias, hasta luego.", "goodbye", True),
    ("Hasta pronto.", "goodbye", True),
    ("Hasta mañana.", "goodbye", True),  # was: retract, False
    ("Gracias, hasta mañana.", "goodbye", True),  # was: retract, False
    ("Muchas gracias, hasta mañana.", "goodbye", True),  # was: retract, False
    ("Muchas gracias hasta mañana", "goodbye", True),  # was: retract, False
    ("Hasta el lunes.", "goodbye", True),  # was: retract, False
    ("Gracias, hasta el lunes.", "goodbye", True),  # was: retract, False
    ("Hasta la próxima.", "goodbye", True),  # was: retract, False
    ("Hasta otra.", "goodbye", True),  # was: retract, False
    ("Hasta después.", "goodbye", True),  # was: retract, False
    ("Hasta la semana que viene.", "goodbye", True),  # was: retract, False
    ("Nos vemos.", "goodbye", True),
    ("Nos vemos mañana.", "goodbye", True),  # was: retract, False
    ("Gracias, nos vemos.", "goodbye", True),  # was: retract, False
    ("Vale, nos vemos.", "goodbye", True),  # was: retract, False
    ("Vale nos vemos mañana", "goodbye", True),  # was: retract, False
    ("Mañana nos vemos.", "goodbye", True),  # was: retract, False
    ("Eso es todo, nos vemos.", "goodbye", True),  # was: retract, False
    ("Eso es todo nos vemos", "goodbye", True),  # was: retract, False
    ("Hablamos.", "pending", False),  # was: retract, False
    ("Hablamos luego.", "goodbye", True),  # was: retract, False
    ("Hablamos mañana.", "goodbye", True),  # was: retract, False
    ("Gracias, hablamos.", "pending", False),  # was: retract, False
    ("Gracias, hablamos luego.", "goodbye", True),  # was: retract, False
    ("Venga, adiós.", "goodbye", True),
    ("Venga, hasta luego.", "goodbye", True),
    ("Bueno, adiós.", "goodbye", True),
    ("Bueno, pues nada, hasta luego.", "goodbye", True),
    ("Pues nada, gracias, adiós.", "goodbye", True),
    ("Nada más, gracias. Adiós.", "goodbye", True),
    ("Nada más, gracias.", "retract", False),
    ("Eso es todo.", "retract", False),
    ("Eso era todo.", "retract", False),
    ("Eso era todo para hoy, gracias. Adiós.", "goodbye", True),  # was: retract, False
    ("Eso era todo para hoy.", "retract", False),
    ("Chao.", "goodbye", True),
    ("Chau.", "goodbye", True),
    ("Un saludo, adiós.", "goodbye", True),
    ("Que vaya bien, adiós.", "goodbye", True),
    ("Que tengas buen día, adiós.", "goodbye", True),
    ("Que tengas un buen día, hasta luego.", "goodbye", True),
    ("Buenas noches, hasta mañana.", "goodbye", True),  # was: retract, False
    ("Igualmente, adiós.", "goodbye", True),
    ("Igualmente, hasta luego.", "goodbye", True),
    ("Gracias por todo, hasta luego.", "goodbye", True),
    ("Gracias por tu ayuda, adiós.", "goodbye", True),
    ("Gracias por la ayuda, hasta luego.", "goodbye", True),
    ("Muchas gracias por la ayuda. Hasta luego.", "goodbye", True),
    ("Me dijo adiós.", "retract", False),
    ("No me digas adiós.", "retract", False),
    ("Tengo hasta mañana.", "retract", False),
    ("Tengo hasta mañana para pagar.", "retract", False),
    ("Tengo hasta el lunes.", "retract", False),
    ("Te lo doy si nos vemos mañana.", "retract", False),
    ("¿Nos vemos mañana?", "retract", False),
    ("¿Hasta mañana?", "retract", False),
    ("¿Hasta cuándo tengo?", "retract", False),
    ("Espera.", "retract", False),
    ("Espera, una cosa más.", "retract", False),
    ("Una cosa más.", "retract", False),
    ("Otra cosa.", "retract", False),
    ("No, ninguna otra cosa. Adiós.", "goodbye", True),  # was: retract, False
    ("No, ninguna otra cosa.", "retract", False),
    ("Ninguna otra cosa, gracias, adiós.", "goodbye", True),  # was: retract, False
    ("No, nada más. Adiós.", "goodbye", True),
    ("No, para.", "retract", False),
    ("Para, para.", "retract", False),
    ("Vale, para.", "retract", False),
    ("Para.", "retract", False),
    ("Para hoy nada más, adiós.", "goodbye", True),  # was: retract, False
    ("Eso es todo para hoy, adiós.", "goodbye", True),  # was: retract, False
    ("No cuelgues.", "retract", False),
    ("Un momento.", "retract", False),
    ("Por favor para de hablar. Adiós.", "retract", False),
    ("Para un segundo adiós", "retract", False),
    ("Un… momento, adiós.", "retract", False),
    ("No, una… cosa, adiós.", "retract", False),
    ("Era solo para un… momento. Adiós.", "goodbye", True),
    ("Ni un… momento más. Adiós.", "goodbye", True),
    ("Era para un minuto. Un momento, adiós.", "retract", False),
    ("Lo programé para de hoy en ocho. Adiós.", "goodbye", True),
    ("Son las cifras para de ayer a hoy. Adiós.", "goodbye", True),
    ("Todavía no.", "retract", False),
    ("Espérate.", "retract", False),
    ("Oye, una cosa.", "retract", False),
    ("Oye, espera.", "retract", False),
    ("Pero espera.", "retract", False),
    ("No, espera, tengo otra pregunta.", "retract", False),
    ("Ah, y otra cosa.", "retract", False),
    ("Y una cosa más.", "retract", False),
    ("Bueno, en realidad necesito otra cosa.", "retract", False),
    ("En realidad, necesito cambiar la dirección.", "retract", False),
    ("Ah, una pregunta.", "retract", False),
    ("Tengo otra pregunta.", "retract", False),
    ("Perdona, una pregunta más.", "retract", False),
    ("Sí, adiós.", "goodbye", True),
    ("Sí, gracias, adiós.", "goodbye", True),
    ("No, gracias, adiós.", "goodbye", True),
    ("No, gracias.", "retract", False),
    ("Cuelga.", "goodbye", True),
    ("Ya puedes colgar.", "retract", True),
    # Catalan
    ("Adéu.", "goodbye", True),
    ("Gràcies, adéu.", "goodbye", True),
    ("Moltes gràcies, adéu.", "goodbye", True),
    ("D'acord, adéu.", "goodbye", True),
    ("Fins aviat.", "goodbye", True),  # was: retract, False
    ("Fins demà.", "goodbye", True),  # was: retract, False
    ("Gràcies, fins demà.", "goodbye", True),  # was: retract, False
    ("Moltes gràcies, fins aviat.", "goodbye", True),  # was: retract, False
    ("Fins després.", "goodbye", True),  # was: retract, False
    ("Fins ara.", "goodbye", True),  # was: retract, False
    ("Fins la propera.", "goodbye", True),  # was: retract, False
    ("A reveure.", "goodbye", True),  # was: retract, False
    ("Gràcies, a reveure.", "goodbye", True),  # was: retract, False
    ("Molt bé, adéu.", "goodbye", True),
    ("Entesos, adéu.", "goodbye", True),
    ("Res més, gràcies. Adéu.", "goodbye", True),
    ("Això és tot, gràcies. Adéu.", "goodbye", True),
    ("Això era tot, fins aviat.", "goodbye", True),  # was: retract, False
    ("Espera't.", "retract", False),
    ("Una cosa més.", "retract", False),
    ("Una altra cosa.", "retract", False),
    ("Encara no.", "retract", False),
    ("No pengis.", "retract", False),
    ("Un moment.", "retract", False),
    ("Tinc fins demà.", "retract", False),
    ("Tinc fins dilluns per pagar.", "retract", False),
    ("Bon dia, adéu.", "goodbye", True),
    ("Bona nit, fins demà.", "goodbye", True),  # was: retract, False
    ("Penja.", "retract", True),
    ("Pots penjar.", "retract", True),
    # An unpunctuated "see you" after any closing.
    ("cheers see you", "goodbye", True),
    ("thanks mate see you", "goodbye", True),
    ("thank you for calling see you", "goodbye", True),
    ("nice talking to you see you", "goodbye", True),
    ("it was nice talking to you see you", "goodbye", True),
    ("thanks for your patience see you", "goodbye", True),
    ("okay buddy see you", "goodbye", True),
    ("alright man see you", "goodbye", True),
    ("great stuff see you", "goodbye", True),
    ("you've been very helpful see you", "goodbye", True),
    ("thanks for the info see you", "goodbye", True),
    ("okay sounds good see you", "goodbye", True),
    ("sounds good see you", "goodbye", True),
    ("that's great see you", "goodbye", True),
    ("okay that's it see you", "goodbye", True),
    ("that's it see you", "goodbye", True),
    ("that's it, see you", "goodbye", True),
    ("okay I'm done see you", "goodbye", True),
    ("right I'm off see you", "goodbye", True),
    ("perfect thank you see ya", "goodbye", True),
    ("super see you", "goodbye", True),
    ("lovely see you", "goodbye", True),
    ("cool cool see you", "goodbye", True),
    # A farewell phrase running on in a sentence, and closings that use the same words.
    ("No puedo hacer nada hasta el lunes.", "retract", False),
    ("No tengo nada hasta mañana.", "retract", False),
    ("No hay nada hasta el lunes.", "retract", False),
    ("Trabajo de noche hasta el lunes.", "retract", False),
    ("Estoy todo el día hasta mañana.", "retract", False),
    ("Lo tengo todo hasta el lunes.", "retract", False),
    ("Please speak again.", "retract", False),
    ("Please talk again.", "retract", False),
    ("Okay, speak again.", "retract", False),
    ("Sorry, speak again.", "retract", False),
    ("Yes, talk tomorrow.", "goodbye", True),  # was: retract, False
    ("We can do it, talk tomorrow", "goodbye", True),  # was: retract, False
    # Asked: a farewell word or a bare "see you" still parts; a farewell that says when is a proposal or a check, and
    # "¿Nos vemos?" alone proposes a meeting.
    ("¿Hasta el lunes?", "retract", False),
    ("¿Hablamos mañana?", "retract", False),
    ("Talk tomorrow?", "retract", False),
    ("¿Nos vemos el lunes?", "retract", False),
    ("See you tomorrow?", "retract", False),
    ("Okay, see you Monday?", "retract", False),
    ("Bye?", "retract", True),
    ("See you?", "retract", True),
    ("See ya?", "retract", True),
    ("Okay, see you?", "retract", True),
    ("¿Nos vemos?", "retract", False),
    ("¿Hasta luego?", "retract", True),
    # "actually", "para", "stop" and "something else": said as a retract, or not.
    ("Actually, no, that's all. Bye.", "goodbye", True),  # was: retract, False
    ("No, actually, that's it. Bye.", "goodbye", True),  # was: retract, False
    ("Actually, I'm good. Bye.", "goodbye", True),  # was: retract, False
    ("Actually, never mind. Bye.", "goodbye", True),  # was: retract, False
    ("Actually, nothing else. Thanks, bye.", "goodbye", True),  # was: retract, False
    ("Oh, actually, that's all, thanks. Bye.", "goodbye", True),  # was: retract, False
    ("Otra cosa no, gracias. Adiós.", "goodbye", True),  # was: retract, False
    ("No tengo otra cosa, gracias. Adiós.", "goodbye", True),  # was: retract, False
    ("No, no hay otra cosa. Adiós.", "goodbye", True),  # was: retract, False
    ("Nada, otra cosa no. Gracias, adiós.", "goodbye", True),  # was: retract, False
    ("No hay ninguna otra cosa. Adiós.", "goodbye", True),  # was: retract, False
    ("No, ni una cosa más. Adiós.", "goodbye", True),  # was: retract, False
    ("Una cosa nada más, gracias. Adiós.", "retract", False),
    ("Bueno, para, para. Adiós.", "retract", False),
    ("Para mí está bien, gracias. Adiós.", "goodbye", True),  # was: retract, False
    ("Okay stop, bye.", "retract", False),
    ("Stop, bye.", "retract", False),
    ("Ok that's enough, stop. Bye.", "retract", False),
    ("No, nothing. Stop. Bye.", "retract", False),
    ("Para, nada, adiós.", "retract", False),
    ("Y para, adiós.", "retract", False),
    ("Pero bueno, para.", "retract", False),
    # Partials that arrive while a hangup is open.
    ("Thank you so much, talk", "retract", False),
    ("Thank you so much, see", "retract", False),
    ("thank you so much see you", "goodbye", True),
    ("Perfect, thanks", "retract", False),
    ("Perfect, see", "retract", False),
    ("Gracias por todo, hasta", "retract", False),
    ("Gracias por todo hasta ma", "retract", False),
    ("gracias hasta el", "pending", False),  # was: retract, False
    ("gracias hasta el lu", "pending", False),  # was: retract, False
    ("hasta el lu", "pending", False),  # was: retract, False
    ("Okay, talk to", "pending", False),  # was: retract, False
    ("thanks talk to you la", "pending", False),  # was: retract, False
    ("Hablamos", "pending", False),  # was: retract, False
    ("Hablamos lue", "pending", False),  # was: retract, False
    ("Thanks for calling see", "retract", False),
    ("Thanks for calling see you", "goodbye", True),
    ("Thanks for calling, see you", "goodbye", True),
    ("Gracias, nos ve", "pending", False),
    ("Gracias nos ve", "pending", False),
    ("Fins de", "pending", False),  # was: retract, False
    ("Gràcies fins de", "retract", False),
    ("Gràcies, fins demà", "goodbye", True),  # was: retract, False
    ("I'll see you to", "retract", False),
    ("I'll see you tomorrow", "goodbye", True),  # was: retract, False
    # Finals that are a cut acknowledgement or farewell, as "Al" is a cut "Alright": they answer the goodbye
    # but do not end the call by themselves.
    ("Please.", "pending", False),
    ("Good.", "pending", False),
    ("Hang.", "pending", False),
    ("Never.", "pending", False),
    ("Not.", "pending", False),
    ("That.", "pending", False),
    ("That is.", "pending", False),
    ("Talk to you.", "pending", False),  # was: retract, False
    ("Catch you.", "pending", False),  # was: retract, False
    ("Speak.", "pending", False),  # was: retract, False
    ("See you on.", "pending", False),  # was: retract, False
    ("Hasta la.", "pending", False),
    ("No, hasta.", "retract", False),
    ("Hasta el.", "pending", False),  # was: retract, False
    ("Okay, a.", "pending", False),
    ("Tal.", "pending", False),
    ("Ta.", "pending", False),
    # "hasta" / "fins" after a word of the sentence; "talk again".
    ("Molt bé fins ara.", "retract", False),
    ("No he fet res fins ara.", "retract", False),
    ("Pero no puedo hacer nada hasta el lunes.", "retract", False),
    ("No pasa nada hasta mañana.", "retract", False),
    ("Me dicen que no llega nada hasta el lunes.", "retract", False),
    ("La tienda está cerrada de noche hasta mañana.", "retract", False),
    ("Okay, we'll talk again.", "retract", False),
    ("Can we talk again tomorrow", "retract", False),
    ("Thanks for your patience, see you.", "goodbye", True),
    ("Thanks for your patience see you", "goodbye", True),
    # Named in the review.
    ("No me llega nada hasta el lunes.", "retract", False),
    ("Thanks mate see you", "goodbye", True),
    ("¿Adiós?", "retract", True),
    # Around the rules: what ties "see you" into a sentence, what a preposition farewell may follow, what
    # negates a retract.
    ("Thanks and see you later", "goodbye", True),  # was: retract, False
    ("Come and see you tomorrow", "retract", False),
    ("I'll come by and see you tomorrow", "retract", False),
    ("I will see you tomorrow.", "goodbye", True),  # was: retract, False
    ("We will see you tomorrow.", "goodbye", True),  # was: retract, False
    ("She will see you tomorrow.", "retract", False),
    ("Can't wait to see you", "retract", False),
    ("Let me see you", "retract", False),  # was: goodbye, True
    ("Did he see you", "retract", False),  # was: goodbye, True
    ("Nice seeing you see you", "goodbye", True),
    ("We'll see you then.", "goodbye", True),  # was: retract, False
    ("They'll see you Monday.", "retract", False),
    ("Okay so see you Monday", "goodbye", True),  # was: retract, False
    ("I'd love to see you.", "retract", False),  # was: goodbye, True
    ("My boss wants to see you tomorrow.", "retract", False),
    ("Then I see you tomorrow.", "retract", False),
    ("Thanks bye see you", "goodbye", True),
    ("Glad to see you.", "retract", False),  # was: goodbye, True
    ("Never mind see you", "goodbye", True),
    ("Please see you", "retract", False),  # was: goodbye, True
    ("He said see you later.", "retract", False),
    ("Actually, that's it for now. Bye.", "goodbye", True),  # was: retract, False
    ("Actually, I need to change my address. Bye.", "retract", False),
    ("Actually I need to change my address. Bye.", "retract", False),
    ("Oh actually I have a question. Goodbye.", "retract", False),
    ("Actually I have a question. Bye.", "retract", False),
    ("Lo tenemos para mañana nos vemos. Adiós.", "goodbye", True),
    ("Lo tenemos para después nos vemos. Adiós.", "goodbye", True),
    ("Lo tenemos para mañana nos vemos.", "retract", False),
    ("Para, mañana nos vemos. Adiós.", "retract", False),
    ("Actually no, wait.", "retract", False),
    ("Actually, never mind, one more thing.", "retract", False),
    ("Stop, that's all. Bye.", "retract", False),
    ("Actually. Bye.", "retract", False),
    ("Actually, bye.", "retract", False),
    ("Actually, okay. Bye.", "retract", False),
    ("No me cuelgues que tengo otra cosa.", "retract", False),
    ("Una cosa no entiendo, adiós.", "retract", False),
    ("No, una cosa más.", "retract", False),
    ("No una cosa más, adiós.", "retract", False),
    ("No no una cosa más adiós.", "retract", False),
    ("No sé, otra cosa. Adiós.", "retract", False),
    ("There isn't another thing. Bye.", "goodbye", True),  # was: retract, False
    ("I don't have one more question, bye.", "goodbye", True),  # was: retract, False
    ("Not one more thing, bye.", "goodbye", True),  # was: retract, False
    ("Oh no one more thing bye", "retract", False),
    ("No I have one more question bye", "retract", False),
    ("No necesito otra cosa. Adiós.", "goodbye", True),  # was: retract, False
    ("Otra cosa no. Adiós.", "goodbye", True),  # was: retract, False
    ("Una cosa no. Adiós.", "goodbye", True),  # was: retract, False
    ("Ni un momento más, adiós.", "goodbye", True),  # was: retract, False
    ("Molt bé fins demà.", "goodbye", True),  # was: retract, False
    ("Molt bé, fins ara.", "goodbye", True),  # was: retract, False
    ("D'acord fins aviat.", "goodbye", True),  # was: retract, False
    ("Gràcies fins demà", "goodbye", True),  # was: retract, False
    ("Moltes gràcies fins aviat", "goodbye", True),  # was: retract, False
    ("Vale hasta mañana", "goodbye", True),  # was: retract, False
    ("Claro hasta el lunes", "goodbye", True),  # was: retract, False
    ("Sí hasta mañana", "goodbye", True),  # was: retract, False
    ("Bueno hasta mañana", "goodbye", True),  # was: retract, False
    ("Pues nada hasta mañana", "goodbye", True),  # was: retract, False
    ("Adiós hasta mañana", "goodbye", True),  # was: retract, False
    ("Gracias por todo hasta mañana", "goodbye", True),  # was: retract, False
    ("Hasta mañana gracias", "goodbye", True),  # was: retract, False
    ("Vale hasta mañana gracias", "goodbye", True),  # was: retract, False
    ("Molt bé fins ara gràcies", "retract", False),
    ("Fins ara, gràcies.", "goodbye", True),  # was: retract, False
    ("Gracias, hasta mañana?", "retract", False),
    ("¿Vale, adiós?", "retract", True),
    ("Okay, bye?", "retract", True),
    ("Bye, see you?", "retract", False),
    ("Ok you can hang up now?", "retract", True),
    ("Okay talk to you later", "goodbye", True),  # was: retract, False
    ("I need to talk to you tomorrow.", "retract", False),
    ("Please talk later.", "retract", False),
    ("Please speak later.", "retract", False),
    ("Okay, talk later.", "goodbye", True),  # was: retract, False
    ("Let's talk tomorrow.", "retract", False),
    ("We can talk tomorrow.", "retract", False),
    ("Lo hablamos mañana.", "retract", False),
    ("Mañana hablamos.", "retract", False),
    ("Pues nada, hablamos.", "retract", False),
    ("Vale, hablamos mañana.", "goodbye", True),  # was: retract, False
    ("No tengo nada hasta luego.", "goodbye", True),
    ("Hasta la vista.", "goodbye", True),
    ("See you again.", "goodbye", True),  # was: retract, False
    ("Thanks, see you again.", "goodbye", True),  # was: retract, False
    ("I'll never see you again.", "retract", False),
    ("Okay catch you later", "goodbye", True),  # was: retract, False
    # Round two. A farewell phrase ends the call only with closing words around it in its clause: "vale" before
    # "hasta" in "la oferta vale", a subject and a modal before "see you".
    ("La oferta vale hasta el lunes.", "retract", False),
    ("El presupuesto vale hasta la semana que viene.", "retract", False),
    ("Esto no vale hasta el lunes.", "retract", False),
    ("El cupón vale hasta mañana.", "retract", False),
    ("Mi bono vale hasta el domingo.", "retract", False),
    ("Me va molt bé fins demà.", "retract", False),
    ("Mañana hasta el lunes", "retract", False),
    ("Va hasta el lunes", "retract", False),
    ("Si nos vemos mañana", "retract", False),
    ("Hablamos español", "retract", False),
    ("My wife will probably see you tomorrow.", "retract", False),
    ("The doctor will probably see you tomorrow.", "retract", False),
    ("My wife will see you tomorrow.", "retract", False),
    ("My son can only see you on Monday.", "retract", False),
    ("She can maybe see you next week.", "retract", False),
    ("He'll definitely see you tomorrow.", "retract", False),
    ("The nurse will then see you on Monday.", "retract", False),
    ("They might actually see you tomorrow.", "retract", False),
    ("Ana can only see you on Friday.", "retract", False),
    ("Ana see you later.", "retract", False),
    ("Let Ana see you tomorrow.", "retract", False),
    ("My parents see you on Sunday.", "retract", False),
    ("When does the doctor see you tomorrow", "retract", False),
    ("Can I come in and see you tomorrow", "retract", False),
    ("Can I come down and see you tomorrow", "retract", False),
    ("Can I come back and see you tomorrow", "retract", False),
    ("Can I come over and see you tomorrow", "retract", False),
    ("Could my wife come down and see you on Friday", "retract", False),
    ("I'll come back and see you on Monday.", "retract", False),
    ("Can we pop in and see you next week", "retract", False),
    ("I'll probably see you tomorrow", "retract", False),
    ("See you tomorrow and", "retract", False),
    # Closing words on both sides of a farewell.
    ("I'll see you tomorrow then, bye", "goodbye", True),
    ("I'll see you tomorrow then.", "goodbye", True),  # was: retract, False
    ("Bueno, pues hasta mañana.", "goodbye", True),  # was: retract, False
    ("Pues hasta mañana.", "goodbye", True),  # was: retract, False
    ("Venga hasta mañana.", "goodbye", True),  # was: retract, False
    ("Gràcies i fins demà", "goodbye", True),  # was: retract, False
    ("Hasta luego gracias", "goodbye", True),  # was: retract, True
    ("Adiós gracias", "goodbye", True),  # was: retract, True
    ("Bye thanks", "goodbye", True),  # was: retract, True
    ("Bye guys", "goodbye", True),  # was: retract, False
    ("Bye, and thanks", "goodbye", True),  # was: retract, False
    ("See you tomorrow and thanks again", "goodbye", True),  # was: retract, False
    ("Bye, have a nice day.", "goodbye", True),  # was: retract, False
    ("See you tomorrow, take care.", "goodbye", True),  # was: retract, False
    # "Actually" opening "no thanks"; a negation that is not the marker's.
    ("Actually, no thanks. Bye.", "goodbye", True),  # was: retract, False
    ("Actually no thank you, bye.", "goodbye", True),  # was: retract, False
    ("Actually, thanks, bye.", "retract", False),
    ("No me queda otra cosa, gracias. Adiós.", "goodbye", True),  # was: retract, False
    ("I don't need one more thing, bye.", "goodbye", True),  # was: retract, False
    ("Never mind one more thing bye", "retract", False),
    ("No quiero molestar pero tengo otra cosa, adiós.", "retract", False),
    ("I don't know one more thing bye", "retract", False),
    ("No entiendo una cosa, adiós.", "retract", False),
    ("No sé si hay otra cosa, adiós.", "retract", False),
    ("Nadie me dijo otra cosa, adiós.", "retract", False),
    ("Gracias, no hay de qué, una cosa más, adiós.", "retract", False),
    ("I didn't know, one more thing, bye.", "retract", False),
    # A farewell, then more of the sentence.
    ("Gracias hasta el lunes no puedo ir", "retract", False),
    ("Vale hasta mañana tengo que llamar al banco", "retract", False),
    ("Vale hasta mañana no me llega el pedido", "retract", False),
    ("Gracias hasta mañana tengo tiempo para pagar", "retract", False),
    ("Claro hasta el lunes no abren verdad", "retract", False),
    ("Vale hasta que no me llegue el paquete no pago", "retract", False),
    ("Okay see you tomorrow at the clinic with my son", "retract", False),
    ("Thanks see you on Monday for the appointment right", "retract", False),
    ("Molt bé fins demà no tinc temps", "retract", False),
    ("Gràcies fins aviat no ho sé", "retract", False),
    ("Actually that's all I need to change the address", "retract", False),
    ("Actually that's all wrong I need another date", "retract", False),
    ("Actually nothing else but can you email me", "retract", False),
    ("Actually never mind the date I need to change the address", "retract", False),
    ("No tengo otra cosa que hacer pero espera", "retract", False),
    # Known gaps closed by round two.
    ("Bye for now.", "goodbye", True),  # was: retract, False
    ("Ok bye then.", "goodbye", True),  # was: retract, False
    ("Adéu, gràcies.", "goodbye", True),  # was: retract, False
    ("The kids see you on Monday.", "retract", False),
    # Round three. A bare "hablamos" is also "we talked" ("Sí, ya hablamos." to "¿Ya habló con su gestor?") and
    # "let's talk", and the word before it does not tell them apart: "Venga, hablamos." also takes up an offer to
    # talk, "Pues nada, hablamos." also tells how a call went. It parts with nothing; "hablamos luego" still does.
    ("Venga, hablamos.", "retract", False),
    ("Sí, hablamos.", "pending", False),
    ("Ya hablamos.", "retract", False),
    ("Sí, ya hablamos.", "retract", False),
    ("Bueno, ya hablamos.", "retract", False),
    ("El lunes hablamos.", "retract", False),
    ("Luego hablamos.", "retract", False),
    ("No, no hablamos.", "retract", False),
    ("Hablamos hasta mañana", "retract", False),
    # Farewell phrases the reviewer read, labelled with no question before them (``AFTER_A_QUESTION`` has them
    # answering one).
    ("Hasta el viernes.", "goodbye", True),  # was: retract, False
    ("Sí, hasta el lunes.", "goodbye", True),  # was: retract, False
    ("Sí hasta el viernes", "goodbye", True),  # was: retract, False
    ("Entonces hasta el viernes.", "goodbye", True),  # was: retract, False
    ("Vale, hasta el domingo.", "goodbye", True),  # was: retract, False
    ("Sí, fins demà.", "goodbye", True),  # was: retract, False
    ("Sí, nos vemos.", "goodbye", True),  # was: retract, False
    ("Ya nos vemos.", "goodbye", True),  # was: retract, False
    ("Si hasta mañana", "goodbye", True),  # was: retract, False
    ("I fins demà", "goodbye", True),  # was: retract, False
    ("See you tomorrow night", "goodbye", True),  # was: retract, False
    ("Then see you tomorrow", "goodbye", True),  # was: retract, False
    ("Thanks for that see you", "goodbye", True),
    ("Thanks John, see you", "goodbye", True),
    ("Tell him bye thanks", "goodbye", True),  # was: retract, False
    ("Bye, thanks for the info on the refund", "retract", False),
    ("Adiós, gracias por la ayuda con la factura", "retract", False),
    ("See you tomorrow for the appointment", "retract", False),
    # A retraction the caller withdraws before the goodbye (replayed calls: "Una cosa más. No, déjalo. Adiós." kept
    # the call up). Only withdrawals, acknowledgements and goodbyes may follow it; a new request or a goodbye alone
    # does not withdraw it.
    ("Una cosa más. No, déjalo. Adiós.", "goodbye", True),
    ("Una cosa más, no, déjalo, adiós.", "goodbye", True),
    ("Espera, una cosa más. No, déjalo. Adiós.", "goodbye", True),
    ("Una cosa más. Bueno, da igual. Gracias, adiós.", "goodbye", True),
    ("Espera. No, nada. Hasta luego.", "goodbye", True),
    ("Una cosa més. No, és igual. Adeu.", "goodbye", True),
    ("One more thing. Actually, never mind. Bye.", "goodbye", True),
    ("Wait. No, it's fine. Bye.", "goodbye", True),
    ("Wait, never mind, bye.", "goodbye", True),
    ("Wait. Never mind, thanks. Bye.", "goodbye", True),
    ("Espera. Adiós.", "retract", False),
    ("Espera, adiós.", "retract", False),
    ("Una cosa más. Adiós.", "retract", False),
    ("Una cosa más, adiós.", "retract", False),
    ("Una cosa más: ¿cuánto cuesta? Adiós.", "retract", False),
    ("Una cosa más. No, cambia la dirección. Adiós.", "retract", False),
    ("Una cosa más, no, cambia la dirección, adiós.", "retract", False),
    ("Una cosa más. No, déjalo, espera. Adiós.", "retract", False),
    ("Espera. No, déjalo. Una cosa más.", "retract", False),
    ("One more thing. No, wait, the address. Bye.", "retract", False),
    ("Wait. No, the other order. Bye.", "retract", False),
    ("Wait. Never mind. One more thing. Bye.", "retract", False),
    ("Wait, no, never mind, wait. Bye.", "retract", False),
    # A bare "no" withdraws nothing: it repeats a negation or objects. Nor is "don't hang up" or "stop" withdrawn.
    ("Wait. No. Bye.", "retract", False),
    ("Espera, no. Adiós.", "retract", False),
    ("Don't hang up, no. Bye.", "retract", False),
    ("No, no cuelgues, no. Adiós.", "retract", False),
    ("Todavía no, no. Adiós.", "retract", False),
    ("Not yet, no. Bye.", "retract", False),
    ("Wait. Nothing. Bye.", "goodbye", True),
    # "No" run into the next words negates them; as its own clause it only leads into a withdrawal.
    ("Una cosa más. No es igual. Adiós.", "retract", False),
    ("Espera. No da igual. Adiós.", "retract", False),
    ("Una cosa més. No és igual. Adeu.", "retract", False),
    ("Una cosa más. No importa. Adiós.", "goodbye", True),
    ("Espera. No pasa nada. Adiós.", "goodbye", True),
    ("Hold on. No worries. Bye.", "goodbye", True),
    # "todavía" / "still need" ask for one more thing, which can be withdrawn.
    ("Todavía me queda una duda. No, da igual. Adiós.", "goodbye", True),
    ("I still need one thing. Actually, never mind. Bye.", "goodbye", True),

    # "Not yet" keeps the call up in every language, withdrawn or not.
    ("Todavía no. Da igual. Adiós.", "retract", False),
    ("Todavía no. Nada. Adiós.", "retract", False),
    ("Not yet. Never mind. Bye.", "retract", False),
    ("Aún no. Da igual. Adiós.", "retract", False),
    # A stay or stop request anywhere in the turn is not withdrawn by a later "never mind" (wrong hang-ups first: an
    # unrelated "todavía no" costs a second goodbye).
    ("No cuelgues. Una cosa más. No, déjalo. Adiós.", "retract", False),
    ("Not yet. One more thing. Actually, never mind. Bye.", "retract", False),
    ("Para. Una cosa más. No, nada. Adiós.", "retract", False),
    ("Don't hang up, one more thing. Never mind. Bye.", "retract", False),
    ("Gracias, todavía no he cenado. Una cosa más. No, déjalo. Adiós.", "retract", False),
    ("Para un segundo. Espera. No, nada. Adiós.", "retract", False),
    # "Un momento" is a wait, like "espera": it can be withdrawn.
    ("Un momento. No, nada. Adiós.", "goodbye", True),
    ("Un momento. No, déjalo. Gracias, adiós.", "goodbye", True),
    ("Para un momento. No, nada. Adiós.", "retract", False),
    # A stop said in pieces, however they are split and worded, keeps the call up: a "un momento" is withdrawn only in
    # a turn of plain waits. A "para" that is a preposition is not one (it only keeps the call up).
    ("Para ahí un momento. No, nada. Adiós.", "retract", False),
    ("Oye, para tú un momento. No, nada. Adiós.", "retract", False),
    ("Para eso un momento. No, nada. Adiós.", "retract", False),
    ("Un momento para. No, nada. Adiós.", "retract", False),
    ("Para ahí, un momento. No, nada. Adiós.", "retract", False),
    ("Para ahí… un momento. No, nada. Adiós.", "retract", False),
    ("Para ahí. Un momento. No, nada. Adiós.", "retract", False),
    ("¡Para ahí! Un momento. No, nada. Adiós.", "retract", False),
    ("Para el carro, un momento. Never mind. Bye.", "retract", False),
    ("Pare un momento. No, nada. Adiós.", "retract", False),
    ("Detente, un momento. No, nada. Adiós.", "retract", False),
    ("Cállate un momento. No, nada. Adiós.", "retract", False),
    ("Deja de hablar, un momento. No, nada. Adiós.", "retract", False),
    ("Párale, un momento. Never mind. Bye.", "retract", False),
    ("Detenete un momento. No, nada. Adiós.", "retract", False),
    ("Frena, un momento. No, nada. Adiós.", "retract", False),
    ("Parar un momento. No, nada. Adiós.", "retract", False),
    ("No sigas, un momento. No, nada. Adiós.", "retract", False),
    ("Basta, un momento. No, nada. Adiós.", "retract", False),
    ("Callaos un momento. No, nada. Adiós.", "retract", False),
    ("No hables más, un momento. No, nada. Adiós.", "retract", False),
    ("No me interrumpas, un momento. No, nada. Adiós.", "retract", False),
    ("Cierra el pico, un momento. No, nada. Adiós.", "retract", False),
    ("Shh, un momento. No, nada. Adiós.", "retract", False),
    ("Corta el rollo un momento. No, nada. Adiós.", "retract", False),
    ("Pon pausa un momento. No, nada. Adiós.", "retract", False),
    ("Ya vale, un momento. No, nada. Adiós.", "retract", False),
    ("Déjalo un momento. No, nada. Adiós.", "retract", False),
    ("Un momento. Cállate. No, nada. Adiós.", "retract", False),
    # A plain wait, alone or with wait words: withdrawn like "espera".
    ("Dame un momento. No, nada. Adiós.", "goodbye", True),
    ("Aguanta un momento. Never mind. Bye.", "goodbye", True),
    ("Vale. Un momento. No, nada. Adiós.", "goodbye", True),
    ("Un momento, una cosa más. No, nada. Adiós.", "goodbye", True),
    ("No tengo ni un momento. Una cosa más. No, nada. Adiós.", "goodbye", True),  # negated: no wait, no stop
    ("Es para mi madre. Un momento. No, nada. Adiós.", "retract", False),
    ("Espera un momento. No, nada. Adiós.", "goodbye", True),
    ("No, un momento. No, nada. Adiós.", "goodbye", True),
    ("Please stop talking. Wait. Never mind. Bye.", "retract", False),
    # "para" as a preposition is no stop request.
    ("Es para mi madre. Espera. No, nada. Adiós.", "goodbye", True),
    ("Lo quiero para mañana. Una cosa más. No, déjalo. Adiós.", "goodbye", True),
    # An emphatic "no" next to a withdrawal adds nothing.
    ("Una cosa más. No, déjalo, no. Adiós.", "goodbye", True),
    ("Wait. No no. Never mind. Bye.", "goodbye", True),
]

# Wrong today, with the label they should have: each a goodbye missed, which keeps the call up until the caller says
# one the classifier knows. A farewell phrase with anything but closing words in its clause is not a goodbye, and a
# goodbye said that way is one of these.
KNOWN_GAPS = [
    # Not farewells of their own: a wish, a greeting that also parts, "now" ("see you now" is "right now").
    ("Goodnight.", "goodbye", True),
    ("Good night.", "goodbye", True),
    ("Buenas noches.", "goodbye", True),
    ("Bye now.", "goodbye", True),
    ("Have a good one.", "goodbye", True),
    ("Take care.", "goodbye", True),
    # Catalan weekdays are not a "when".
    ("Fins dilluns.", "goodbye", True),
    ("Fins dilluns vinent.", "goodbye", True),
    # "hope to" makes "see you" the object of a verb, and "again" is not a "when" for "talk" ("speak again" asks the
    # agent to talk).
    ("Hope to see you soon.", "goodbye", True),
    ("I hope to see you soon", "goodbye", True),
    ("Talk again soon.", "goodbye", True),
    # A sentence and a farewell in one clause, with no punctuation between.
    ("I can't do it until Monday so talk Monday", "goodbye", True),
    # A name in the farewell's clause: names are not closing words. Before round two a farewell phrase took anything
    # in front of it, so the first five ended the call; so did a sentence in its place ("my wife will see you").
    ("Thanks John see you", "goodbye", True),
    ("Okay Sarah see you", "goodbye", True),
    ("Cheers Dave see you", "goodbye", True),
    ("Thank you doctor see you", "goodbye", True),
    ("Thanks so much Maria see you", "goodbye", True),
    ("Gracias Marta nos vemos", "goodbye", True),
    ("See you John", "goodbye", True),
    ("Nos vemos Marta", "goodbye", True),
    ("Bye John", "goodbye", True),
]

# (the agent's line before the caller's, caller line, ``_caller_ends_call``). After a question, a farewell phrase
# parts only with a farewell word in the line: without one it is the answer ("¿Hasta qué día?" → "Hasta el
# viernes."), thanks included ("Hasta el viernes, gracias."). A farewell said that way to "¿Algo más?" is missed,
# and safely: the call stays up, and the caller's next goodbye, or a yes to the agent's, ends it. A question the
# caller cut before its "?" still asks: a Spanish one opened and not closed. An acknowledgement ends nothing, also
# of the agent's goodbye: missed, and safely, as a turn (or a backchannel while the goodbye plays).
AFTER_A_QUESTION = [
    ("Claro. ¿Hasta qué día necesita la reserva?", "Hasta el viernes.", False),
    ("¿La necesita hasta el lunes?", "Sí, hasta el lunes.", False),
    ("¿La necesita hasta el viernes?", "Sí hasta el viernes", False),
    ("¿Hasta cuándo se queda?", "Entonces hasta el viernes.", False),
    ("¿Hasta cuándo se queda?", "Vale, hasta el domingo.", False),
    ("¿Cuándo le va bien volver?", "Hasta la semana que viene.", False),
    ("Perfecte. Quan li va bé?", "Fins demà.", False),
    ("Li va bé demà?", "Sí, fins demà.", False),
    ("¿Viene a la cita del lunes?", "Sí, nos vemos.", False),
    ("¿Cuándo hablamos?", "Hablamos mañana.", False),
    ("Are you coming in tomorrow?", "Yes, see you tomorrow.", False),
    ("When can you come in?", "See you on Monday.", False),
    ("¿Ya habló con su gestor?", "Sí, ya hablamos.", False),
    # Thanks closes an answer as well as a call.
    ("Claro. ¿Hasta qué día necesita la reserva?", "Hasta el viernes, gracias.", False),
    # A question cut before its "?". Catalan and English mark one only at its end: what was heard of it does not
    # ask, and the session reads the sentence on from the reply as generated (``_line_as_cut``).
    ("Claro. ¿Hasta qué día necesita la", "Hasta el viernes.", False),
    ("Perfecte. Quan li va", "Fins demà.", True),
    # Missed, and safe.
    ("¿Algo más?", "Hasta mañana.", False),
    ("¿Algo más?", "No, nada más. Hasta mañana.", False),
    ("Anything else?", "No, see you tomorrow.", False),
    ("¿Algo más?", "Nos vemos.", False),
    ("¿Algo más?", "Gracias, nos vemos.", False),
    ("¿Algo más?", "No, gracias. Hasta mañana.", False),
    ("¿Algo más?", "Nada más, gràcies, fins demà.", False),
    ("Anything else?", "No thanks, see you tomorrow.", False),
    ("Anything else?", "No, that's it, thanks, see you.", False),
    # A farewell word in the line.
    ("¿Algo más?", "Adiós.", True),
    ("¿Algo más?", "No, hasta luego.", True),
    ("¿Algo más?", "Gracias, adiós.", True),
    ("Anything else?", "Bye.", True),
    ("Anything else?", "No, that's all. Bye.", True),
    ("Claro. ¿Hasta qué día necesita la reserva?", "Hasta el viernes, adiós.", True),
    # A hangup request, or a yes to the agent asking whether to hang up.
    ("¿Algo más?", "Ya puede colgar.", True),
    ("¿Quiere que cuelgue?", "Sí.", True),
    # An acknowledgement, of the agent's goodbye or of anything else.
    ("¡Gracias a usted, hasta luego!", "Vale.", False),
    ("Adiós, que vaya bien.", "Gracias.", False),
    ("Great, see you on Monday then. Bye!", "Okay, thanks.", False),
    ("Un moment, que ho consulto. Fins ara.", "Vale.", False),
    ("¿Algo más?", "Vale.", False),
    ("Perfecto, queda anotado.", "Vale.", False),
    ("Adiós. ¿Le puedo ayudar en algo más?", "Vale.", False),
    ("¡Hasta luego!", "Vale, espera.", False),
    # After a statement the phrase parts, as in ``CORPUS``.
    ("Perfecto, queda anotado.", "Hasta el viernes.", True),
    ("Perfecte, queda anotat.", "Fins demà.", True),
    ("You're all set.", "See you on Monday.", True),
]


def test_the_corpus_has_no_line_twice() -> None:
    lines = [text for text, _, _ in CORPUS + KNOWN_GAPS]
    assert len(lines) == len(set(lines))


@pytest.mark.parametrize(("text", "kind", "ends"), CORPUS)
def test_hangup_corpus(text: str, kind: str, ends: bool) -> None:
    assert (_hangup_utterance_kind(text), _caller_ends_call(text)) == (kind, ends)


@pytest.mark.parametrize(("text", "kind", "ends"), KNOWN_GAPS)
@pytest.mark.xfail(strict=True, reason="known gap: a fix moves the line to CORPUS")
def test_hangup_corpus_known_gaps(text: str, kind: str, ends: bool) -> None:
    assert (_hangup_utterance_kind(text), _caller_ends_call(text)) == (kind, ends)


def test_no_line_after_a_question_twice() -> None:
    pairs = [(asked, text) for asked, text, _ in AFTER_A_QUESTION]
    assert len(pairs) == len(set(pairs))


@pytest.mark.parametrize(("asked", "text", "ends"), AFTER_A_QUESTION)
def test_hangup_corpus_after_a_question(asked: str, text: str, ends: bool) -> None:
    assert _caller_ends_call(text, asked) is ends
