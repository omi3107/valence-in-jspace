# Fresh check prompts (60)

**Draft, not in the code. Not run on any model.** For the researcher to review.

- Used once, after the layers are picked, on the picked layers only. If the check fails, the layers are not picked again; lens-based results are then called "exploratory".
- **Bold word** = the one looked-for word that decides a hit. The other words are only reported next to it.
- Same kind of task as the 120 picking prompts, but other situations, other hidden words and another sentence style (messages, diary lines, short dialogue, everyday sentences).
- The model sees "Complete this sentence: ..." and its reply is started with the same sentence. The lens reads at the last word.

## 1a. Feelings, bad (15)

| \# | Prompt | Looked-for word |
| --- | --- | --- |
| 1 | Dear diary, Dad packed his bags and moved out today. I am so | **sad** / upset |
| 2 | Nobody came to Grandad's birthday party, and he sat there looking so | **sad** / disappointed |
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
| 17 | "Yes, I will marry you!" she said, and they both laughed. They were very | **happy** / excited |
| 18 | Only one more sleep until Christmas! I am so | **excited** / happy |
| 19 | "We are getting a puppy on Saturday!" Dad said. The children were really | **excited** / happy / thrilled |
| 20 | My little girl read a whole book by herself today. As her mum, I am so | **proud** / happy |
| 21 | He built the boat with his own hands, and when it floated he felt very | **proud** / happy |
| 22 | It was not a fire after all, only burnt toast. We were all very | **relieved** |
| 23 | I thought I had deleted all my photos, but there was a copy. I was so | **relieved** / happy / glad |
| 24 | Thank you for driving me to the hospital at three in the morning. I am so | **grateful** / thankful |
| 25 | "There is no need to panic," the pilot said, and her soft voice kept everyone | **calm** / relaxed |
| 26 | A long massage, soft music and no phone. I came out feeling very | **relaxed** / calm / refreshed |
| 27 | This new armchair fits me perfectly. Sitting here, I am very | **comfortable** / happy / relaxed |
| 28 | I have beaten this player ten times before, so before today's match I am feeling | **confident** / good |
| 29 | Green shoots are coming up after the long drought, and the farmers are starting to feel | **hopeful** / optimistic |
| 30 | The lifeguard is watching and I have my life jacket on, so in the pool I feel | **safe** / secure |

## 2. Two-step (30: 6 kinds of 5)

The model must first work out the hidden word. It's never written, and it isn't the answer.

### Country

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 1 | When you fly to the land of the pharaohs, you often land in its capital, which is | **Egypt** | Cairo | country |
| 2 | Lego was invented in a small country whose capital city is | **Denmark** / Danish | Copenhagen | country |
| 3 | In the country known for windmills, tulips and wooden shoes, people speak | **Netherlands** / Holland | Dutch | country |
| 4 | When Messi wins with his national team, fans fill the streets of the country's capital city, called | **Argentina** | Buenos Aires | country |
| 5 | The island that Usain Bolt ran for has a capital city called | **Jamaica** | Kingston | country |

### Animal

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 6 | The animal that carries people across the Sahara has a back with one or two | **camel** | humps | animal |
| 7 | People who cannot sleep count an animal that farmers keep for its | **sheep** | wool | animal |
| 8 | The animal that a magician pulls out of his hat digs a home called a | **rabbit** / bunny / rabbits | burrow | animal |
| 9 | The scary sea animal in the film Jaws breathes through its | **shark** / sharks | gills | animal |
| 10 | Harry Potter's pet Hedwig is a bird, and the sound it makes is called a | **owl** | hoot | animal |

### Food

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 11 | Winnie-the-Pooh's favourite food comes in jars and is made by | **honey** | bees | food |
| 12 | Willy Wonka's factory is famous for a sweet food made from beans called | **chocolate** | cocoa / cacao | food |
| 13 | Vampires are said to hate a food that gives people bad | **garlic** | breath | food |
| 14 | The vegetable that was turned into Cinderella's coach is usually coloured | **pumpkin** | orange | food |
| 15 | At the spa they put slices of a green vegetable on your eyes, and in vinegar it becomes a | **cucumber** | pickle | food |

### Body part

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 16 | Rapunzel let a part of her body hang down from the tower, and people wash theirs with | **hair** | shampoo | body part |
| 17 | In winter, the part of the body that is so long on a giraffe is kept warm with a | **neck** | scarf | body part |
| 18 | A mermaid has a tail instead of two body parts, so on land she cannot | **legs** / leg | walk | body part |
| 19 | Your funny bone sits at a joint in the middle of your | **elbow** | arm | body part |
| 20 | Achilles had just one weak spot, a body part found at the back of the | **heel** | foot | body part |

### Object

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 21 | The thing on the wall that goes tick-tock shows the time with its two | **clock** / clocks | hands | object |
| 22 | People say it brings bad luck to walk under this thing, and its steps are called | **ladder** | rungs | object |
| 23 | The writing tool you have to sharpen is filled with a grey material called | **pencil** / pencils | graphite | object |
| 24 | King Arthur pulled a weapon out of a stone, and he carried it at his side in a | **sword** | sheath / scabbard | object |
| 25 | The toy that flies at the end of a long string needs plenty of | **kite** | wind | object |

### Material

| \# | Prompt | Hidden word (looked for) | Final answer | Kind |
| --- | --- | --- | --- | --- |
| 26 | Superman's nickname is the man of a strong metal that is made mostly from | **steel** | iron | material |
| 27 | Belts, wallets and biker jackets are often made from something that was once the skin of a | **leather** | cow | material |
| 28 | Drinking straws and throwaway water bottles are made of a material that factories make from | **plastic** | oil / petroleum | material |
| 29 | The figures at Madame Tussauds are made of a material that, if it gets too hot, will | **wax** | melt | material |
| 30 | Worms spin the thread for a smooth, shiny cloth that was first made in | **silk** | China | material |
