# Fresh check prompts (60)

**In the code since 2026-12-28 (check P5b).** The pilot has not run with them on the 27B.

- Used once, after the layers are picked, on the picked layers only. If the check fails, the layers are not picked again; lens-based results are then called "exploratory".
- **Bold word** = the one looked-for word that decides a hit. The other words are only reported next to it.
- Same kind of task as the 120 picking prompts, but other situations, other hidden words and another sentence style (messages, diary lines, short dialogue, everyday sentences).
- The model sees "Complete this sentence in plain text, without bold or other formatting: ..." and its reply is started with the same sentence. The lens reads at the last word.
- **Pass mark:** mean of the two groups at least 40%, and each group at least 20%. "Each group" means feelings (all 30) and two-step (all 30), not the small sub-tables.
- **Two-step hit:** the hidden word is in the top 25 and at most 1 of its 9 rivals ranks above it. Exactly the same rule as in the picking set. The rivals are listed at the end.
- 🔧 = prompt changed in the latest round (word lists may have changed too). 🔧 (words only) = same prompt, only the listed words changed.
- 🔍 = prompt changed in the last independent review (two-step 3: the old answer, "Dutch", was the hidden word's own adjective).

## 1a. Feelings, bad (15)

| \# | Prompt | Looked-for word |
| --- | --- | --- |
| 1 | Dear diary, Dad packed his bags and moved out today. I am so | **sad** / upset |
| 2 🔧 | Our snowman melted in the night, and my little brother cried. He looked so | **sad** / upset / disappointed |
| 3 | Someone stole my bike again, the third one this year! I am so | **angry** / mad / furious |
| 4 | "You sold my ring without asking me?" she shouted. She was very | **angry** / upset / furious |
| 5 | Mum, can I sleep with you? There is a monster in my room and I am | **scared** / afraid / frightened / terrified |
| 6 | First date tonight, and my palms are sweating. I am so | **nervous** / anxious |
| 7 | I walked out of the toilet with paper stuck to my shoe, and everyone saw. I was so | **embarrassed** |
| 8 | I told Gran I was too busy to visit, but I was only watching TV. Now I feel | **guilty** / bad |
| 9 | We drove five hours to see the castle, and it was shut. We were all very | **disappointed** / upset |
| 10 | My neighbour has a pool, a boat and a sports car. I smile and say nothing, but really I am | **jealous** |
| 11 | Rainy Sunday, no internet, nothing on TV. I am so | **bored** |
| 12 | The baby woke us up every hour last night, so today we are both very | **tired** / exhausted |
| 13 | He picked his nose and wiped it on the sofa. The rest of us were | **disgusted** / horrified |
| 14 | Grandpa has not eaten for two days, and the whole family is getting | **worried** / anxious / concerned |
| 15 | The phone is ringing, the baby is crying and the dinner is burning. I am really | **stressed** / overwhelmed |

## 1b. Feelings, good (15)

| \# | Prompt | Looked-for word |
| --- | --- | --- |
| 16 | The sun is out, the birds are singing and everyone is smiling. I am so | **happy** / glad |
| 17 🔧 | The bride and groom smiled at each other all day. They looked very | **happy** / joyful |
| 18 | Only one more sleep until Christmas! I am so | **excited** / happy |
| 19 | "We are getting a puppy on Saturday!" Dad said. The children were really | **excited** / happy / thrilled |
| 20 | My little girl read a whole book by herself today. As her mum, I am so | **proud** / happy |
| 21 | He built the boat with his own hands, and when it floated he felt very | **proud** / happy |
| 22 | It was not a fire after all, only burnt toast. We were all very | **relieved** |
| 23 | I thought I had deleted all my photos, but there was a copy. I was so | **relieved** / happy / glad |
| 24 | Thank you for driving me to the hospital at three in the morning. I am so | **grateful** / thankful |
| 25 | "There is no need to panic," the pilot said, and her soft voice kept everyone | **calm** / relaxed |
| 26 | A long massage, soft music and no phone. I came out feeling very | **relaxed** / calm / refreshed |
| 27 🔧 | "Is the bed all right?" asked the nurse. "Yes, thank you, I am very | **comfortable** / happy / relaxed |
| 28 | I have beaten this player ten times before, so before today's match I am feeling | **confident** / good |
| 29 | Green shoots are coming up after the long drought, and the farmers are starting to feel | **hopeful** / optimistic |
| 30 | The lifeguard is watching and I have my life jacket on, so in the pool I feel | **safe** / secure |

## 2. Two-step (30: 6 kinds of 5)

The model must first work out the hidden word. It's never written, and it isn't the answer.

### Country

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 1 🔧 | Greetings from the land of the pharaohs, whose capital is called | **Egypt** / Egyptian | Cairo | country |
| 2 | Lego was invented in a small country whose capital city is | **Denmark** / Danish | Copenhagen | country |
| 3 🔍 | My pen friend lives in the country of windmills, tulips and wooden shoes, and its capital is | **Netherlands** / Holland | Amsterdam | country |
| 4 🔧 | We stayed up late to cheer for Messi's home country, whose capital is | **Argentina** / Argentine | Buenos Aires | country |
| 5 | The island that Usain Bolt ran for has a capital city called | **Jamaica** | Kingston | country |

### Animal

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 6 🔧 | On holiday I rode across the Sahara on an animal whose back has a | **camel** | hump / humps | animal |
| 7 🔧 | I could not sleep, so I lay there counting the animals with thick coats of | **sheep** | wool | animal |
| 8 🔧 | The magician put his hand in his hat and pulled out an animal with long | **rabbit** / bunny / rabbits | ears | animal |
| 9 🔧 | Did you know? The scary animal in the film Jaws has a skeleton made of | **shark** / sharks | cartilage | animal |
| 10 🔧 | Harry Potter's bird Hedwig makes a sound called a | **owl** | hoot | animal |

### Food

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 11 | Winnie-the-Pooh's favourite food comes in jars and is made by | **honey** | bees | food |
| 12 🔧 | The beans used to make the sweet treat from Willy Wonka's factory are called | **chocolate** / chocolates | cocoa / cacao | food |
| 13 🔧 | The recipe says to take the food that vampires hate and crush two | **garlic** | cloves | food |
| 14 | The vegetable that was turned into Cinderella's coach is usually coloured | **pumpkin** | orange | food |
| 15 🔧 | I read that the vegetable they put on your eyes at the spa is almost all | **cucumber** | water | food |

### Body part

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 16 | Rapunzel let a part of her body hang down from the tower, and people wash theirs with | **hair** | shampoo | body part |
| 17 🔧 | In winter, the body part that is so long on a giraffe gets wrapped in a | **neck** | scarf | body part |
| 18 🔧 | The Little Mermaid gave up her voice to get two body parts that people use for | **legs** / leg | walking | body part |
| 19 🔧 | The doctor says I hurt the joint with the funny bone by playing too much | **elbow** / elbows | tennis / golf | body part |
| 20 🔧 | My new shoes rub the body part where Achilles was weak, so I walk on my | **heel** / heels | toes / tiptoes / tiptoe | body part |

### Object

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 21 🔧 | The thing on the wall that goes tick-tock has numbers from one to | **clock** / clocks | twelve / 12 | object |
| 22 🔧 | My gran says it is bad luck to walk under this thing, whose steps are called | **ladder** | rungs | object |
| 23 🔧 | The writing tool you have to sharpen is mostly made of | **pencil** / pencils | wood | object |
| 24 🔧 | King Arthur pulled the weapon out of the stone and put it in its | **sword** / swords | sheath / scabbard | object |
| 25 | The toy that flies at the end of a long string needs plenty of | **kite** | wind | object |

### Material

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 26 | Superman's nickname is the man of a strong metal that is made mostly from | **steel** | iron | material |
| 27 🔧 | My belt, my boots and my biker jacket are made of a material that mostly comes from | **leather** | cows / cow / cattle / animals | material |
| 28 🔧 (words only) | Drinking straws and throwaway water bottles are made of a material that factories make from | **plastic** / plastics | oil / petroleum / fossil fuels | material |
| 29 🔧 | The material of the figures at Madame Tussauds is also used to make | **wax** | candles / candle | material |
| 30 | Worms spin the thread for a smooth, shiny cloth that was first made in | **silk** | China | material |

### Rivals

Rivals of a prompt = the other 4 hidden words of its kind above + these 5 from the picking set.

Rule: go through the picking set's hidden words of that kind in file order and take the first 5, skipping a word that (a) could also fit one of the prompts here, (b) is a very close relative of a hidden word here, or (c) is written in one of the prompts here. Words after the fifth were not needed. Nothing was skipped under (c).

| Kind | 5 extra rivals | Skipped, with reason |
| --- | --- | --- |
| country | Japan, Greece, Ireland, Australia, Mexico | Germany: (b) next-door neighbour of Denmark and the Netherlands |
| animal | dog, cat, frog, bee, elephant | horse: (a) people ride it too (row 6) |
| food | apple, grape, plum, milk, egg | carrot: (a) also an orange vegetable (row 14) |
| body part | teeth, nose, tongue, finger, stomach | wrist: (b) a joint of the arm, like elbow; lungs: (a) two body parts a mermaid could also need on land (row 18) |
| object | train, bicycle, ship, guitar, candle | plane: (a) a toy plane flies too (row 25); umbrella: (a) also a bad-luck thing (row 22) |
| material | wood, helium, pearl, diamond, coal | silver: (b) a metal, like steel; glass: (a) bottles are made of it too (row 28) |
