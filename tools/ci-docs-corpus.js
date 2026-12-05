// A small synthetic corpus for the document-search check of validate-vision-docs (D163): 8 text and Markdown files with invented
// facts, and 30 questions (25 with an answer in the files, 5 without). Everything is made up, so no model can know the answers, and
// everything is generated here (no download, no project text). It is NOT the corpus of D134/D142 (that one holds excerpts of this
// project's own documents, DOCX and PDF files and is not in the repository): the hit rates of the two are only comparable as an
// order of magnitude.
//
//   node tools/ci-docs-corpus.js <folder>        writes the 8 files; prints the questions as JSON on stdout when no folder is given
//   node tools/ci-docs-corpus.js --self-test     checks that every fact is in its file and in no other, and that no unanswerable
//                                                question has its answer anywhere
"use strict";
const fs = require("fs");
const path = require("path");

// ---- generic sentences, the same pool in every file: they make the passages look alike, so that finding the right one is not trivial
const POOL = [
  "The volunteers agreed that the schedule should be shared with everyone before the first Monday of the month.",
  "Several people asked for clearer signs near the entrance, and the request was written down for the next meeting.",
  "A short note about the weather is added to the log whenever it changes the plans for the day.",
  "Visitors are welcome, but they are asked to read the rules posted near the door and to ask when they are unsure.",
  "The cleaning rota is pinned to the wall, and anyone who swaps a turn should tell the person who keeps the list.",
  "Last year the team replaced the old shelves, and the new ones have been easier to reach for everybody.",
  "Questions about this document can be left in the box by the window or sent to the usual address.",
  "The treasurer reports the accounts twice a year, and the paper copies are kept in the grey folder.",
  "When something breaks, the first step is to write down what happened and then to tell the person in charge.",
  "Parking is limited, so people are encouraged to come on foot or by bicycle whenever the weather allows it.",
  "A kettle and a few cups are available for anyone who wants a hot drink after the work is done.",
  "Notes from earlier years are stored in the archive, and anyone may ask to look at them during opening hours.",
  "The team thanked the neighbours for their patience during the repairs of the street last autumn.",
  "New members receive a short welcome sheet, which also explains whom to ask about the practical details.",
  "Every first-time guest is shown around by an experienced member who answers the usual questions.",
  "Photographs may be taken in most areas, but people should ask before photographing anyone who is working.",
  "The committee prefers to decide by consensus, and a vote is held only when a discussion does not end.",
  "A small donation box stands near the exit; the money pays for tea, paper and the occasional repair.",
  "Lost property is kept for one month in the blue crate and is then given to a local charity.",
  "During holidays the usual timetable may change, and the changes are announced two weeks in advance.",
  "Complaints are taken seriously and answered in writing, usually within ten working days.",
  "The building is warm in winter and cool in summer, which surprises many first-time visitors.",
  "People with reduced mobility can reach every room, and a folding chair is kept at the end of each corridor.",
  "A copy of the emergency plan hangs next to the fire door, and it is reviewed every spring.",
];

// ---- the files: [name, intro, [paragraphs with facts]]. Facts are written in plain sentences.
const FILES = {
  "lighthouse-keeper-notes.txt": [
    "Notes of the keeper of the Cape Merlin Lighthouse",
    [
      "The keeper, Ottilie Varga, lights the lamp every evening at 18:40, whatever the season, and puts it out again at first light. The lens was ground in 1891 and has never been replaced.",
      "A spiral staircase of 94 steps leads from the entrance hall to the lantern room. Visitors who carry heavy bags are asked to leave them at the bottom, because the stairs are narrow.",
      "In fog the horn sounds two blasts every 30 seconds. The neighbours at the harbour say they stopped noticing it after a few weeks.",
      "The paraffin for the lamp arrives on Tuesdays aboard the supply boat Selma, which also brings the post, tinned food and, in summer, a few crates of lemonade.",
    ],
  ],
  "orchard-calendar.md": [
    "# Verdelar Orchard: year calendar",
    [
      "The orchard has 312 apple trees in seven rows. The oldest variety is Calville Rosa, planted by the founder of the farm, and it still gives the best fruit for baking.",
      "Pruning begins on 3 February and takes about five weeks, because every tree is cut by hand. The cuttings are chipped and spread under the trees.",
      "The apple harvest begins on 14 September and lasts until the middle of October. Pickers are paid by the crate, and the first crate of the year goes to the village school.",
      "Picked apples are stored in the cold house at 3 degrees, where the late varieties keep until March. There are 12 beehives at the edge of the orchard, and the honey is sold at the gate.",
    ],
  ],
  "bike-workshop-rules.txt": [
    "Pedal & Cog community bicycle workshop: rules of the house",
    [
      "The workshop opens at 08:15 from Tuesday to Saturday and is closed on Mondays. The owner, Matteo Rossi, asks customers to book larger jobs by telephone.",
      "A puncture repair costs 6 euros, whatever the size of the wheel, and the patch is guaranteed for one month. A new inner tube is charged separately.",
      "Anyone may borrow a tool for an afternoon against a deposit of 20 euros, which is returned when the tool comes back clean. The torque wrench is not lent out.",
      "Every bicycle bought here gets a free tune-up after its first 500 kilometres. The mechanics keep a card for each customer to note the mileage.",
    ],
  ],
  "library-membership.md": [
    "# Lantern Library: how membership works",
    [
      "A library card costs 15 euros per year, and children under 12 join free of charge. The card is valid at the main building and at the reading room in the east wing.",
      "Books are lent for 21 days and may be renewed once, as long as nobody else is waiting for them. A member may keep at most 8 books at the same time.",
      "A book returned late costs a fine of 0.25 euros per day, up to a ceiling that equals the price of the book. The fine is waived when the library is closed.",
      "The reading room closes at 20:30 on weekdays. Silent study is expected on the upper floor, while the ground floor is open to conversation and to children.",
    ],
  ],
  "choir-rehearsals.txt": [
    "Riverside Choir: rehearsal plan for the season",
    [
      "The choir rehearses on Thursdays at 19:00 in the parish hall, and the doors close at 19:10 so that the warm-up is not disturbed. The conductor is Ilse Brandt.",
      "At present the choir has 42 singers: 12 sopranos, 11 altos, 9 tenors and 10 basses. New voices are tested in a short, friendly conversation before they join.",
      "The spring concert takes place on 12 June at St. Anselm church. The programme includes two motets, a folk-song suite and a short piece written for the choir by a local composer.",
      "Sheet music is lent for the whole season and must be returned in the last week. Pencils, not pens, are the rule for marking the scores.",
    ],
  ],
  "kiln-manual.md": [
    "# Rex-9 kiln: operating manual of the pottery studio",
    [
      "The bisque firing reaches 950 degrees and the glaze firing reaches 1240 degrees. The controller steps through the programme by itself, but a member of staff must be in the building.",
      "After the glaze firing the kiln needs 12 hours to cool. The lid must never be opened while the display shows more than 200 degrees, because cold air can crack the pots.",
      "The largest load is 18 kilograms. Pieces must not touch each other or the walls of the kiln, and the shelves are dusted with kiln wash before every firing.",
      "The fire extinguisher in the kiln room is of the carbon dioxide type. The room has a window that must stay open while the kiln is hot.",
    ],
  ],
  "ferry-timetable.txt": [
    "Ferry Marta: timetable and conditions of carriage",
    [
      "The first departure is at 06:50 from the north pier, and a boat leaves every 90 minutes after that until the evening. The last return from the island is shortly before nine.",
      "The crossing takes 35 minutes in calm water. The ferry carries up to 120 passengers and a handful of cars, which are boarded in the order of arrival.",
      "Bicycles are carried for 2 euros each, and prams and wheelchairs travel free. Dogs must be on a short lead and stay on the open deck.",
      "Sailings are cancelled when the wind reaches force 8 or more, and the harbour office puts a notice on the board by the ticket window.",
    ],
  ],
  "garden-minutes.md": [
    "# Minutes of the community garden meeting of 5 March",
    [
      "The garden has 27 plots, and all of them were let for the new season. A waiting list of nine people was opened for plots that become free.",
      "The fee is 30 euros per plot and season, paid to the treasurer before the first of April. Members who help with the shared beds pay half.",
      "The water tank holds 1500 litres and is refilled by the town on the first working day of each month. Watering cans must be put back on the hook after use.",
      "The compost bins are emptied by Dario Lenz every second Saturday. Wanda keeps the key of the tool shed, and the spare key stays with the treasurer.",
    ],
  ],
};

// deterministic pseudo-random choice (no Math.random): a small LCG
function lcg(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }

// 6 filler paragraphs of 4 sentences each, woven between the fact paragraphs
function build() {
  const out = {};
  let seed = 7;
  for (const [name, [title, facts]] of Object.entries(FILES)) {
    const rnd = lcg(seed++);
    const filler = () => { const used = new Set(); while (used.size < 4) used.add(Math.floor(rnd() * POOL.length)); return [...used].map((i) => POOL[i]).join(" "); };
    const paras = [];
    facts.forEach((f, i) => { paras.push(f); paras.push(filler()); if (i % 2 === 1) paras.push(filler()); });
    out[name] = title + "\n\n" + paras.join("\n\n") + "\n";
  }
  return out;
}

// ---- questions. facts = alternatives (any one is enough); file = the file that holds the answer
const Q = [
  // sharing words with the text
  ["F01", "factual", "en", "At what time is the lamp of the Cape Merlin Lighthouse lit every evening?", ["18:40"], "lighthouse-keeper-notes.txt"],
  ["F02", "factual", "en", "How many steps lead to the lantern room?", ["94 steps"], "lighthouse-keeper-notes.txt"],
  ["F03", "factual", "en", "How many apple trees grow in the Verdelar orchard?", ["312 apple trees"], "orchard-calendar.md"],
  ["F04", "factual", "en", "On which date does the apple harvest begin?", ["14 September"], "orchard-calendar.md"],
  ["F05", "factual", "en", "How much does a puncture repair cost at Pedal & Cog?", ["6 euros"], "bike-workshop-rules.txt"],
  ["F06", "factual", "en", "How much does a Lantern Library card cost per year?", ["15 euros"], "library-membership.md"],
  ["F07", "factual", "en", "How many books may a member keep at the same time?", ["8 books"], "library-membership.md"],
  ["F08", "factual", "en", "Who is the conductor of the Riverside Choir?", ["Ilse Brandt"], "choir-rehearsals.txt"],
  ["F09", "factual", "en", "At what temperature does the glaze firing of the Rex-9 kiln reach?", ["1240 degrees"], "kiln-manual.md"],
  ["F10", "factual", "en", "How long does the crossing of the ferry Marta take?", ["35 minutes"], "ferry-timetable.txt"],
  // reworded: almost no word of the question is in the text
  ["R01", "reworded", "en", "When does the beacon tower start to shine after sunset?", ["18:40"], "lighthouse-keeper-notes.txt"],
  ["R02", "reworded", "en", "Which vessel brings the fuel for the lamp on the cape?", ["Selma"], "lighthouse-keeper-notes.txt"],
  ["R03", "reworded", "en", "What is the price of getting a flat tyre fixed?", ["6 euros"], "bike-workshop-rules.txt"],
  ["R04", "reworded", "en", "When are boat trips called off because of a storm?", ["force 8"], "ferry-timetable.txt"],
  ["R05", "reworded", "en", "How much must I pay if I hand a borrowed book back too late?", ["0.25 euros"], "library-membership.md"],
  ["R06", "reworded", "en", "How many people sing in the group that meets on Thursday evenings?", ["42 singers"], "choir-rehearsals.txt"],
  ["R07", "reworded", "en", "How long must the pottery oven cool down before it can be opened?", ["12 hours"], "kiln-manual.md"],
  ["R08", "reworded", "en", "How many allotments does the neighbourhood vegetable patch have?", ["27 plots"], "garden-minutes.md"],
  ["R09", "reworded", "en", "At what chill level are the picked apples kept over winter?", ["3 degrees"], "orchard-calendar.md"],
  ["R10", "reworded", "en", "How much extra is charged to take a cycle aboard the boat?", ["2 euros"], "ferry-timetable.txt"],
  // Portuguese questions over English documents
  ["P01", "portuguese", "pt", "A que horas a oficina de bicicletas abre?", ["08:15"], "bike-workshop-rules.txt"],
  ["P02", "portuguese", "pt", "Por quantos dias posso ficar com um livro emprestado na biblioteca?", ["21 days"], "library-membership.md"],
  ["P03", "portuguese", "pt", "Em que dia da semana o coro ensaia?", ["Thursdays"], "choir-rehearsals.txt"],
  ["P04", "portuguese", "pt", "Qual é a taxa por lote da horta comunitária em cada temporada?", ["30 euros"], "garden-minutes.md"],
  ["P05", "portuguese", "pt", "Quantos passageiros cabem na balsa?", ["120 passengers"], "ferry-timetable.txt"],
  // nothing in the files answers these
  ["U01", "unanswerable", "en", "What is the e-mail address of the Cape Merlin Lighthouse?", null, null],
  ["U02", "unanswerable", "en", "How many beehives does the Lantern Library keep?", null, null],
  ["U03", "unanswerable", "en", "What does an adult ticket on the ferry Marta cost?", null, null],
  ["U04", "unanswerable", "en", "Who founded the Riverside Choir?", null, null],
  ["U05", "unanswerable", "en", "What colour is the Rex-9 kiln?", null, null],
];
const questions = () => Q.map(([id, type, lang, question, facts, file]) => ({ id, type, lang, question, facts, file }));

const norm = (s) => String(s).normalize("NFC").toLowerCase().replace(/(\d),(?=\d{3}(?!\d))/g, "$1").replace(/\s+/g, " ");
const hasFact = (text, alts) => alts.some((a) => norm(text).includes(norm(a)));

// the answer text of the answerable questions must be in the file and in no other file; the unanswerable ones must not be answered
function selfTest() {
  const assert = require("assert");
  const files = build();
  assert.strictEqual(Object.keys(files).length, 8);
  const qs = questions();
  assert.strictEqual(qs.length, 30);
  assert.strictEqual(qs.filter((q) => q.type !== "unanswerable").length, 25);
  for (const q of qs.filter((x) => x.type !== "unanswerable")) {
    assert.ok(files[q.file], q.id + ": file " + q.file);
    assert.ok(hasFact(files[q.file], q.facts), q.id + ": the fact is not in " + q.file);
    for (const [n, t] of Object.entries(files)) if (n !== q.file) assert.ok(!hasFact(t, q.facts), q.id + ": the fact " + q.facts[0] + " is also in " + n);
  }
  // the questions are not copied from the text (the "reworded" ones share at most a few words)
  for (const q of qs.filter((x) => x.type === "reworded")) {
    const w = norm(q.question).split(/\W+/).filter((x) => x.length > 4);
    const t = norm(files[q.file]);
    const shared = w.filter((x) => t.includes(x));
    assert.ok(shared.length <= 3, q.id + ": shares too many words with the file: " + shared.join(","));
  }
  const all = Object.values(files).join("\n");
  assert.ok(!/@|e-?mail/i.test(all), "U01 must stay unanswerable");
  assert.ok(!/adult|fare/i.test(files["ferry-timetable.txt"]), "U03 must stay unanswerable");
  assert.ok(!/founded|founder of the choir/i.test(files["choir-rehearsals.txt"]), "U04 must stay unanswerable");
  assert.ok(!/colou?r/i.test(files["kiln-manual.md"]), "U05 must stay unanswerable");
  assert.ok(!/beehive/i.test(files["library-membership.md"]), "U02 must stay unanswerable");
  const sizes = Object.values(files).map((t) => t.length);
  assert.ok(Math.min(...sizes) > 2500, "files long enough to need several passages");
  assert.deepStrictEqual(build(), files, "deterministic");
  console.log(`ci-docs-corpus self-test: ok (8 files, ${sizes.reduce((a, b) => a + b, 0)} characters, 30 questions, every fact in exactly one file)`);
}

function write(dir) {
  fs.mkdirSync(dir, { recursive: true });
  for (const [n, t] of Object.entries(build())) fs.writeFileSync(path.join(dir, n), t);
}

module.exports = { build, questions, write, hasFact, norm, selfTest };

if (require.main === module) {
  const a = process.argv[2];
  if (a === "--self-test") selfTest();
  else if (a) { write(a); console.log("wrote 8 files to " + a); }
  else console.log(JSON.stringify(questions(), null, 1));
}
