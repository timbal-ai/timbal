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
    ("Buenas noches.", "retract", False),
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
    ("I can't do it until Monday so talk Monday", "goodbye", True),  # was: retract, False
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
    ("I hope to see you soon", "retract", False),
    ("Hope to see you soon.", "retract", False),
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
    ("Please see you", "goodbye", True),
    ("He said see you later.", "retract", False),
    ("Actually, that's it for now. Bye.", "goodbye", True),  # was: retract, False
    ("Actually, I need to change my address. Bye.", "retract", False),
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
    ("Sí hasta mañana", "retract", False),
    ("Bueno hasta mañana", "retract", False),
    ("Pues nada hasta mañana", "retract", False),
    ("Adiós hasta mañana", "goodbye", True),  # was: retract, False
    ("Gracias por todo hasta mañana", "retract", False),
    ("Hasta mañana gracias", "retract", True),  # was: retract, False
    ("Vale hasta mañana gracias", "retract", True),  # was: retract, False
    ("Molt bé fins ara gràcies", "retract", False),
    ("Fins ara, gràcies.", "retract", False),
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
    ("Talk again soon.", "retract", False),
]

# Wrong today, with the label they should have. Missed goodbyes keep the call up; "The kids see you on Monday" ends
# it: a noun subject before "see you" is not told from a closing by the words before it.
KNOWN_GAPS = [
    ("Goodnight.", "goodbye", True),
    ("Good night.", "goodbye", True),
    ("Bye now.", "goodbye", True),
    ("Bye for now.", "goodbye", True),
    ("Ok bye then.", "goodbye", True),
    ("Have a good one.", "goodbye", True),
    ("Take care.", "goodbye", True),
    ("Adéu, gràcies.", "goodbye", True),
    ("Fins dilluns.", "goodbye", True),
    ("Fins dilluns vinent.", "goodbye", True),
    ("Venga, hablamos.", "goodbye", True),
    ("The kids see you on Monday.", "retract", False),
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
