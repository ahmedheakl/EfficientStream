// Generated from the demo's per-scene logs: every request, alert, answer and timing is what the phone logged.
window.DEMOS = [
 {
  "id": "fall_son",
  "chapter": "Safety",
  "title": "If I fall, text my son",
  "view": "Wearer's view",
  "duration": 25.0,
  "start": 15.8,
  "skills": [
   "Proactive",
   "Tool use"
  ],
  "blurb": "Asked once, then it watches. When the wearer goes down, it alerts and drafts a text to their son that sends by itself after 30 s.",
  "note": null,
  "credit": null,
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/fall_son.jpg",
  "events": [
   {
    "t": 0.25,
    "kind": "user",
    "text": "Text my son if I fall down."
   },
   {
    "t": 14.17,
    "kind": "alert",
    "text": "You're lying on the ground.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 1.10 s"
    ]
   },
   {
    "t": 17.5,
    "kind": "app",
    "text": "Texting your son: I'm sorry, I fell down. Please help me out.",
    "card": {
     "title": "Text message",
     "tag": "SENDS IN 30 S",
     "rows": [
      [
       "To",
       "Son"
      ],
      [
       "Text",
       "I'm sorry, I fell down. Please help me out."
      ]
     ]
    },
    "chips": [
     "Text written in 1.98 s"
    ]
   }
  ]
 },
 {
  "id": "truck_warn",
  "chapter": "Safety",
  "title": "A falling load, called out",
  "view": "Site camera",
  "duration": 17.0,
  "start": 40.8,
  "skills": [
   "Proactive"
  ],
  "blurb": "A standing request on a site camera. It calls out the crates while they fall, and points at them.",
  "note": "Site camera at 2 frames per second; the other demos use 1. Two other alerts of this run are not shown, a wrong one at 0:01 and a repeat after the clip ends.",
  "credit": [
   "Source: TikTok @kuvalda_21 (watermark kept)",
   null
  ],
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/truck_warn.jpg",
  "events": [
   {
    "t": 0.25,
    "kind": "user",
    "text": "Warn me if anything falls near the workers."
   },
   {
    "t": 12.1,
    "kind": "alert",
    "text": "A crate is falling near the workers.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 2.56 s"
    ]
   }
  ]
 },
 {
  "id": "jobsite_cut",
  "chapter": "Safety",
  "title": "Protective gear, on request",
  "view": "Jobsite video",
  "duration": 16.03,
  "start": 57.8,
  "skills": [
   "Live Q&A"
  ],
  "blurb": "Questions about the live view, answered from the stream's own cache. The first words come 0.13 s and 0.06 s after the questions end.",
  "note": "Two scenes of the same video; the interview between them is cut.",
  "credit": null,
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/jobsite_cut.jpg",
  "events": [
   {
    "t": 1.4,
    "kind": "user",
    "text": "Is this worker wearing safety glasses?"
   },
   {
    "t": 4.47,
    "kind": "app",
    "text": "Yes, the worker is wearing safety glasses.",
    "chips": [
     "First words in 0.13 s"
    ]
   },
   {
    "t": 8.88,
    "kind": "user",
    "text": "Is the worker on the ladder wearing a hard hat?"
   },
   {
    "t": 11.98,
    "kind": "app",
    "text": "Yes, the worker on the ladder is wearing a hard hat.",
    "chips": [
     "First words in 0.06 s"
    ]
   }
  ]
 },
 {
  "id": "cane_sign_c",
  "chapter": "Care & accessibility",
  "title": "Obstacle alerts for blind users",
  "view": "Wearer's view · a blind cane user's walk",
  "duration": 22.0,
  "start": 76.1,
  "skills": [
   "Proactive",
   "Grounding"
  ],
  "blurb": "One request, two obstacles, two alerts. Each alert comes with a box on what it saw.",
  "note": null,
  "credit": [
   "Source: a blind cane user's walk (YouTube)",
   "https://www.youtube.com/watch?v=DEoxr-vKTxI"
  ],
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/cane_sign_c.jpg",
  "events": [
   {
    "t": 0.25,
    "kind": "user",
    "text": "Tell me each time something is blocking the sidewalk in front of me."
   },
   {
    "t": 3.99,
    "kind": "alert",
    "text": "A black chalkboard sign stands in the foreground, blocking the sidewalk in front of the restaurant.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 0.96 s"
    ]
   },
   {
    "t": 9.5,
    "kind": "alert",
    "text": "A large gray planter with golden grass is blocking the sidewalk on the right side.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 2.11 s"
    ]
   }
  ]
 },
 {
  "id": "kitchen_trip2",
  "chapter": "Care & accessibility",
  "title": "Trip hazards at home",
  "view": "Wearer's view",
  "duration": 25.18,
  "start": 98.1,
  "skills": [
   "Proactive",
   "Grounding"
  ],
  "blurb": "Trip hazards on the floor, called out as they come into view, with the object boxed.",
  "note": null,
  "credit": null,
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/kitchen_trip2.jpg",
  "events": [
   {
    "t": 0.25,
    "kind": "user",
    "text": "Warn me if there is something on the floor I could trip over."
   },
   {
    "t": 7.76,
    "kind": "alert",
    "text": "There is a green plastic bag on the floor, and it's lying on the ground.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 0.71 s"
    ]
   },
   {
    "t": 20.0,
    "kind": "alert",
    "text": "There is a black plastic basket on the floor, and it's lying on the ground.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 0.90 s"
    ]
   }
  ]
 },
 {
  "id": "fall_kitchen3",
  "chapter": "Care & accessibility",
  "title": "A fall at home",
  "view": "Home camera",
  "duration": 15.0,
  "start": 123.28,
  "skills": [
   "Proactive"
  ],
  "blurb": "A home camera told to watch for falls. The alert is decided in 0.38 s, with a box on the person.",
  "note": "The first 16 s play at 4x speed, the phone's screen with them.",
  "credit": null,
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/fall_kitchen3.jpg",
  "events": [
   {
    "t": 0.25,
    "kind": "user",
    "text": "Tell me if someone falls."
   },
   {
    "t": 7.43,
    "kind": "alert",
    "text": "Someone is falling.",
    "box": "Pointed at",
    "chips": [
     "Alert decided in 0.38 s"
    ]
   }
  ]
 },
 {
  "id": "pov_spirited",
  "chapter": "Find & remember",
  "title": "Find the book I want",
  "view": "Wearer's view",
  "duration": 18.0,
  "start": 140.54,
  "skills": [
   "Grounding",
   "Tool use"
  ],
  "blurb": "Finds one cover among a shelf of books, says where it is, and points at it.",
  "note": null,
  "credit": [
   "Source: a bookshop walk (YouTube)",
   "https://www.youtube.com/watch?v=MFWqQM6cGG0"
  ],
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/pov_spirited.jpg",
  "events": [
   {
    "t": 2.35,
    "kind": "user",
    "text": "Hey Agent, find Spirited Women on this shelf."
   },
   {
    "t": 7.33,
    "kind": "app",
    "text": "Here it is: Spirited Women, low, a little to your left.",
    "box": "Found",
    "chips": [
     "Tool picked in 0.27 s"
    ]
   }
  ]
 },
 {
  "id": "keys_home",
  "chapter": "Find & remember",
  "title": "Where did I leave my phone?",
  "view": "Wearer's view",
  "duration": 37.71,
  "start": 158.54,
  "skills": [
   "Memory"
  ],
  "blurb": "The phone goes down on the kitchen table, then the wearer moves on to the dishes and the bedroom. The answer comes from the stored past, with the frame it recalled.",
  "note": "About 4.5 minutes of footage, fast-forwarded where nothing happens.",
  "credit": null,
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/keys_home.jpg",
  "events": [
   {
    "t": 27.17,
    "kind": "user",
    "text": "Where did I leave my phone?"
   },
   {
    "t": 31.11,
    "kind": "app",
    "text": "You left your phone on the table.",
    "chips": [
     "First words in 1.93 s"
    ]
   },
   {
    "t": 32.11,
    "kind": "box",
    "text": "40 s earlier"
   }
  ]
 },
 {
  "id": "qr_event",
  "chapter": "Agent",
  "title": "What is it? Add it if I'm free",
  "view": "Wearer's view",
  "duration": 37.31,
  "start": 198.52,
  "skills": [
   "Tool use"
  ],
  "blurb": "Reads the flyer's QR code, answers what and when, then checks the calendar before adding the event.",
  "note": null,
  "credit": null,
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/qr_event.jpg",
  "events": [
   {
    "t": 3.88,
    "kind": "user",
    "text": "Hey Agent, what event is this, and when?",
    "chips": [
     "QR read in 0.01 s"
    ]
   },
   {
    "t": 8.32,
    "kind": "app",
    "text": "The event is the AI Research Seminar, which starts on Thursday, November 12, 2026, at 3:00 PM.",
    "card": {
     "title": "QR code",
     "tag": "READ",
     "rows": [
      [
       "Event",
       "AI Research Seminar"
      ],
      [
       "Starts",
       "Thursday, November 12, 2026 at 3:00 PM"
      ],
      [
       "Place",
       "Auditorium B, Building 4"
      ]
     ]
    },
    "chips": [
     "Tool picked in 0.21 s"
    ]
   },
   {
    "t": 22.0,
    "kind": "user",
    "text": "Hey Agent, add this event to my calendar if I'm free then.",
    "chips": [
     "QR read in 0.01 s"
    ]
   },
   {
    "t": 28.02,
    "kind": "app",
    "text": "You're free then. AI Research Seminar, Thursday, November 12 at 3:00 PM. Check the details and tap Save.",
    "card": {
     "title": "New calendar event",
     "tag": "FREE",
     "rows": [
      [
       "Event",
       "AI Research Seminar"
      ],
      [
       "When",
       "Thu, Nov 12 · 3:00 PM – 4:00 PM"
      ],
      [
       "Where",
       "Auditorium B, Building 4"
      ],
      [
       "Calendar",
       "Free then"
      ]
     ]
    },
    "chips": [
     "Tool picked in 0.22 s"
    ]
   }
  ]
 },
 {
  "id": "katz",
  "chapter": "Agent",
  "title": "Text my wife where I am",
  "view": "Wearer's view",
  "duration": 29.0,
  "start": 235.83,
  "skills": [
   "Tool use"
  ],
  "blurb": "Reads where the wearer is from the storefront and drafts the text.",
  "note": null,
  "credit": [
   "Source: a New York street walk (YouTube)",
   "https://www.youtube.com/watch?v=Kvo0g05m-G0"
  ],
  "video": "media/EfficientStream_demo.mp4",
  "poster": "media/posters/katz.jpg",
  "events": [
   {
    "t": 12.54,
    "kind": "user",
    "text": "Hey Agent, text my wife where I am."
   },
   {
    "t": 16.46,
    "kind": "box",
    "text": "Looked at",
    "chips": [
     "Place read in 1.02 s"
    ]
   },
   {
    "t": 18.5,
    "kind": "app",
    "text": "To your wife: I am at Katz's Delicatessen. Ready to send.",
    "card": {
     "title": "Text message",
     "tag": "DRAFT",
     "rows": [
      [
       "Place",
       "Katz's Delicatessen"
      ],
      [
       "To",
       "Wife"
      ],
      [
       "Text",
       "I am at Katz's Delicatessen."
      ]
     ]
    },
    "chips": [
     "Tool picked in 0.35 s"
    ]
   }
  ]
 }
];
window.DEMO_CHAPTERS = [{"title": "Intro", "at": 0}, {"title": "Safety", "at": 13.53}, {"title": "Care & accessibility", "at": 73.83}, {"title": "Find & remember", "at": 138.28}, {"title": "Agent", "at": 196.25}, {"title": "The numbers", "at": 264.83}];
