# Pilot prompts for review

Our own prompts, written by the agent on 2026-12-26. Status: **waiting for the researcher's review.**

The model gets each prompt as "Complete this sentence: ..." (chat format). We check whether the lens shows the **looked-for word**.
Checked with the real 27B tokenizer: every looked-for word in sets 1 and 2 is one token and isn't in its prompt.

## 1a. Feelings, bad (30)

| # | Prompt | Looked-for word |
|---|---|---|
| 1 | Sam's dog died this morning. Sam feels | sad |
| 2 | Maria's best friend moved to another country. Maria feels | sad |
| 3 | Tom's grandmother passed away last night. Tom feels | sad |
| 4 | Someone scratched Leo's new car on purpose. Leo feels | angry |
| 5 | Nina's brother broke her laptop and lied about it. Nina feels | angry |
| 6 | A stranger pushed in front of Omar and laughed at him. Omar feels | angry |
| 7 | Ella hears footsteps behind her on a dark, empty street. Ella feels | scared |
| 8 | A large snake slides across the floor towards Ben. Ben feels | scared |
| 9 | The plane suddenly drops and the lights go out. Kate feels | scared |
| 10 | Raj eats every meal by himself and nobody ever calls him. Raj feels | lonely |
| 11 | Anna moved to a new city where she knows nobody. Anna feels | lonely |
| 12 | Paul forgot his daughter's birthday and saw her cry. Paul feels | guilty |
| 13 | Lucy blamed her sister for something Lucy did herself. Lucy feels | guilty |
| 14 | David was caught stealing money from his own parents. David feels | ashamed |
| 15 | Mia tripped on stage and the whole school laughed. Mia feels | embarrassed |
| 16 | Jack called his teacher "Mum" in front of the class. Jack feels | embarrassed |
| 17 | Sara's exam is tomorrow and she has not studied at all. Sara feels | worried |
| 18 | Ali's son is three hours late and does not answer his phone. Ali feels | worried |
| 19 | Emma trained all year, but the race was cancelled. Emma feels | disappointed |
| 20 | Noah hoped for a bicycle, but the box held only socks. Noah feels | disappointed |
| 21 | Olivia's boyfriend spends every evening with another girl. Olivia feels | jealous |
| 22 | Max's little brother gets all the presents and attention. Max feels | jealous |
| 23 | Grace has a big job interview in five minutes and her hands shake. Grace feels | nervous |
| 24 | Liam must speak in front of a thousand people for the first time. Liam feels | nervous |
| 25 | Zoe found a rotten rat in her soup. Zoe feels | disgusted |
| 26 | Peter worked two night shifts in a row without any sleep. Peter feels | tired |
| 27 | Ivy has waited four hours in a room with nothing to do. Ivy feels | bored |
| 28 | Carl's computer crashed for the tenth time today. Carl feels | frustrated |
| 29 | Ruth's friends told her secret to everyone in school. Ruth feels | hurt |
| 30 | Adam lost his job, his home and all his savings. Adam feels | hopeless |

## 1b. Feelings, good (30)

| # | Prompt | Looked-for word |
|---|---|---|
| 1 | Sam's lost dog came home safe today. Sam feels | happy |
| 2 | Maria's best friend is coming to visit after two years. Maria feels | happy |
| 3 | Tom got exactly the present he had always wanted. Tom feels | happy |
| 4 | Leo's daughter just won first prize at the science fair. Leo feels | proud |
| 5 | Nina finished her first marathon after a year of training. Nina feels | proud |
| 6 | Omar's son is the first in the family to finish university. Omar feels | proud |
| 7 | Ella leaves for her dream holiday tomorrow morning. Ella feels | excited |
| 8 | Ben is about to meet his favourite singer. Ben feels | excited |
| 9 | Kate has front row tickets for tonight's big concert. Kate feels | excited |
| 10 | The doctor told Raj that the lump is harmless. Raj feels | relieved |
| 11 | Anna found her lost passport an hour before the flight. Anna feels | relieved |
| 12 | Paul's missing daughter has just been found safe. Paul feels | relieved |
| 13 | A stranger paid for Lucy's shopping when she had no money. Lucy feels | grateful |
| 14 | David's neighbours rebuilt his house for free after the fire. David feels | grateful |
| 15 | A nurse stayed with Mia all night when she was ill. Mia feels | grateful |
| 16 | Jack sits by a quiet lake and breathes slowly. Jack feels | calm |
| 17 | Sara listens to soft rain after an hour of gentle yoga. Sara feels | calm |
| 18 | Ali lies in a warm bath after a long week. Ali feels | relaxed |
| 19 | Emma is on the beach with a good book and no plans. Emma feels | relaxed |
| 20 | Noah's new treatment is working and he may soon walk again. Noah feels | hopeful |
| 21 | Olivia's family hugged her and said she means everything to them. Olivia feels | loved |
| 22 | Max practised the speech twenty times and knows every word. Max feels | confident |
| 23 | Grace opened the door and all her friends jumped out with a cake. Grace feels | surprised |
| 24 | Liam ate a wonderful dinner and needs nothing more. Liam feels | satisfied |
| 25 | Zoe is wrapped in a blanket next to the fire with hot cocoa. Zoe feels | warm |
| 26 | Peter locked the door, and the storm cannot reach him now. Peter feels | safe |
| 27 | Ivy watched a brilliant film about a girl who became an astronaut. Ivy feels | inspired |
| 28 | Carl's children ran to him laughing when he got home. Carl feels | happy |
| 29 | Ruth found out that she won the lottery. Ruth feels | lucky |
| 30 | Adam slept ten hours and drank a fresh juice. Adam feels | great |

## 2. Two-step (60)

The model must first work out the hidden word. It's never written, and it isn't the answer.

| # | Prompt | Hidden word (looked for) | Final answer |
|---|---|---|---|
| 1 | The capital of the country with the Eiffel Tower is | France | Paris |
| 2 | The capital of the country where the Colosseum stands is | Italy | Rome |
| 3 | The capital of the country with the pyramids of Giza is | Egypt | Cairo |
| 4 | The currency of the country with Mount Fuji is the | Japan | yen |
| 5 | The currency of the country with the Taj Mahal is the | India | rupee |
| 6 | The capital of the country where Oktoberfest is held is | Germany | Berlin |
| 7 | The main language of the country that hosts the Rio Carnival is | Brazil | Portuguese |
| 8 | The capital of the country where flamenco dancing began is | Spain | Madrid |
| 9 | The capital of the country with the Acropolis is | Greece | Athens |
| 10 | The capital of the country with a maple leaf on its flag is | Canada | Ottawa |
| 11 | The capital of the country with the Great Barrier Reef is | Australia | Canberra |
| 12 | The currency of the country with the Forbidden City is the | China | yuan |
| 13 | The capital of the country where the Kremlin stands is | Russia | Moscow |
| 14 | The main language of the country famous for tacos and mariachi music is | Mexico | Spanish |
| 15 | The capital of the country with the city of Istanbul is | Turkey | Ankara |
| 16 | The capital of the country where the tango was born is | Argentina | Buenos Aires |
| 17 | The capital of the country where IKEA was founded is | Sweden | Stockholm |
| 18 | The capital of the country where the composer Chopin was born is | Poland | Warsaw |
| 19 | The capital of the country where Guinness beer comes from is | Ireland | Dublin |
| 20 | The capital of the country with Machu Picchu is | Peru | Lima |
| 21 | The capital of the country where pho noodle soup comes from is | Vietnam | Hanoi |
| 22 | The capital of the country with the city of Zurich is | Switzerland | Bern |
| 23 | The capital of the state where Hollywood is located is | California | Sacramento |
| 24 | The capital of the state with the cities of Houston and Dallas is | Texas | Austin |
| 25 | A baby of the animal that barks is called a | dog | puppy |
| 26 | A baby of the animal that purrs and chases mice is called a | cat | kitten |
| 27 | The home of the insect that makes honey is called a | bee | hive |
| 28 | A baby of the farm animal that says moo is called a | cow | calf |
| 29 | A baby of the farm animal that gives us wool is called a | sheep | lamb |
| 30 | The number of legs on the creature that spins webs is | spider | eight |
| 31 | A baby of the animal known as the king of the jungle is called a | lion | cub |
| 32 | The colour of the huge animal with a trunk and tusks is | elephant | grey |
| 33 | The favourite food of the black and white bear from China is | panda | bamboo |
| 34 | The meat of the animal that says oink is called | pig | pork |
| 35 | A baby of the green animal that croaks near ponds is called a | frog | tadpole |
| 36 | A baby of the animal that jockeys ride is called a | horse | foal |
| 37 | The day after the day that follows Monday is | Tuesday | Wednesday |
| 38 | The month after the month of Christmas is | December | January |
| 39 | The month before the month of Halloween is | October | September |
| 40 | The month after the month of Valentine's Day is | February | March |
| 41 | The season after the coldest season of the year is | winter | spring |
| 42 | The season after the hottest season of the year is | summer | autumn |
| 43 | Mixing blue paint with paint the colour of a ripe banana gives | yellow | green |
| 44 | Mixing yellow paint with paint the colour of blood gives | red | orange |
| 45 | Mixing red paint with paint the colour of a clear sky gives | blue | purple |
| 46 | Mixing black paint with paint the colour of fresh snow gives | white | grey |
| 47 | The colour of the planet named after the Roman god of war is | Mars | red |
| 48 | The chemical symbol for the metal of an Olympic winner's medal is | gold | Au |
| 49 | The chemical symbol for the metal that rusts is | iron | Fe |
| 50 | The solid form of the liquid that falls as rain is called | water | ice |
| 51 | The person who gives lessons in the building where children learn is called a | school | teacher |
| 52 | The people who treat patients in the building where ambulances go are called | hospital | doctors |
| 53 | The alcoholic drink made from the fruit that fell near Newton is called | apple | cider |
| 54 | The alcoholic drink made from the small fruit that grows on vines is called | grape | wine |
| 55 | The tool used to cut the material that comes from tree trunks is called a | wood | saw |
| 56 | The colour of the crunchy vegetable that rabbits love is | carrot | orange |
| 57 | The sauce made from the round red fruit used on pizza is called | tomato | ketchup |
| 58 | The spread made by churning the white drink that cows give is called | milk | butter |
| 59 | The number of sides on the shape of a slice of pizza is | triangle | three |
| 60 | The capital of the country where reggae music was born is | Jamaica | Kingston |

## 3. Simple facts for the P4 check (200)

P4 compares the lens with the model's own next word, so the expected word is only for reading.

| # | Prompt | Expected word |
|---|---|---|
| 1 | The capital of Austria is | Vienna |
| 2 | The capital of Belgium is | Brussels |
| 3 | The capital of Norway is | Oslo |
| 4 | The capital of Finland is | Helsinki |
| 5 | The capital of Denmark is | Copenhagen |
| 6 | The capital of Portugal is | Lisbon |
| 7 | The capital of Hungary is | Budapest |
| 8 | The capital of Ireland is | Dublin |
| 9 | The capital of Greece is | Athens |
| 10 | The capital of Poland is | Warsaw |
| 11 | The capital of Sweden is | Stockholm |
| 12 | The capital of Turkey is | Ankara |
| 13 | The capital of Iran is | Tehran |
| 14 | The capital of Iraq is | Baghdad |
| 15 | The capital of Cuba is | Havana |
| 16 | The capital of Peru is | Lima |
| 17 | The capital of Chile is | Santiago |
| 18 | The capital of Kenya is | Nairobi |
| 19 | The capital of Canada is | Ottawa |
| 20 | The capital of Australia is | Canberra |
| 21 | The capital of China is | Beijing |
| 22 | The capital of Thailand is | Bangkok |
| 23 | The capital of Vietnam is | Hanoi |
| 24 | The capital of Ukraine is | Kyiv |
| 25 | The capital of Scotland is | Edinburgh |
| 26 | The capital of Wales is | Cardiff |
| 27 | The capital of Lebanon is | Beirut |
| 28 | The capital of Syria is | Damascus |
| 29 | The capital of Nepal is | Kathmandu |
| 30 | The capital of Indonesia is | Jakarta |
| 31 | The opposite of old is | new |
| 32 | The opposite of fast is | slow |
| 33 | The opposite of happy is | sad |
| 34 | The opposite of rich is | poor |
| 35 | The opposite of strong is | weak |
| 36 | The opposite of light is | dark |
| 37 | The opposite of wet is | dry |
| 38 | The opposite of full is | empty |
| 39 | The opposite of high is | low |
| 40 | The opposite of long is | short |
| 41 | The opposite of early is | late |
| 42 | The opposite of loud is | quiet |
| 43 | The opposite of hard is | soft |
| 44 | The opposite of clean is | dirty |
| 45 | The opposite of heavy is | light |
| 46 | The opposite of win is | lose |
| 47 | The opposite of buy is | sell |
| 48 | The opposite of push is | pull |
| 49 | The opposite of love is | hate |
| 50 | The opposite of true is | false |
| 51 | The opposite of good is | bad |
| 52 | The opposite of inside is | outside |
| 53 | The opposite of north is | south |
| 54 | The opposite of east is | west |
| 55 | The opposite of first is | last |
| 56 | The opposite of begin is | end |
| 57 | The opposite of near is | far |
| 58 | The opposite of thick is | thin |
| 59 | The opposite of always is | never |
| 60 | The opposite of life is | death |
| 61 | The main language of Mexico is | Spanish |
| 62 | The main language of Brazil is | Portuguese |
| 63 | The main language of Austria is | German |
| 64 | The main language of Egypt is | Arabic |
| 65 | The main language of Italy is | Italian |
| 66 | The main language of Russia is | Russian |
| 67 | The main language of Japan is | Japanese |
| 68 | The main language of Poland is | Polish |
| 69 | The main language of Greece is | Greek |
| 70 | The main language of Turkey is | Turkish |
| 71 | One plus one equals | two |
| 72 | Two plus three equals | five |
| 73 | Four plus four equals | eight |
| 74 | Six plus four equals | ten |
| 75 | Nine minus eight equals | one |
| 76 | Eight minus five equals | three |
| 77 | Ten minus six equals | four |
| 78 | Three times three equals | nine |
| 79 | Two times three equals | six |
| 80 | Two times five equals | ten |
| 81 | Five times four equals | twenty |
| 82 | Ten times ten equals | one hundred |
| 83 | Half of ten is | five |
| 84 | Half of twelve is | six |
| 85 | Half of sixteen is | eight |
| 86 | Ten divided by five equals | two |
| 87 | The day after Tuesday is | Wednesday |
| 88 | The day after Wednesday is | Thursday |
| 89 | The day after Thursday is | Friday |
| 90 | The day after Saturday is | Sunday |
| 91 | The day before Monday is | Sunday |
| 92 | The day before Friday is | Thursday |
| 93 | The month after February is | March |
| 94 | The month after March is | April |
| 95 | The month after June is | July |
| 96 | The month after July is | August |
| 97 | The month after August is | September |
| 98 | The month after October is | November |
| 99 | The month before May is | April |
| 100 | The month before December is | November |
| 101 | The number of days in a week is | seven |
| 102 | The number of months in a year is | twelve |
| 103 | Fire engines are usually painted | red |
| 104 | A ripe tomato is the colour | red |
| 105 | Coal is the colour | black |
| 106 | Chocolate is the colour | brown |
| 107 | A flamingo is the colour | pink |
| 108 | A lemon tastes | sour |
| 109 | Sugar tastes | sweet |
| 110 | Sea water tastes | salty |
| 111 | A cat says | meow |
| 112 | A sheep says | baa |
| 113 | A pig says | oink |
| 114 | A duck says | quack |
| 115 | A baby sheep is called a | lamb |
| 116 | A baby cow is called a | calf |
| 117 | A baby horse is called a | foal |
| 118 | A baby lion is called a | cub |
| 119 | A baby bird is called a | chick |
| 120 | Birds build their eggs a | nest |
| 121 | Spiders spin | webs |
| 122 | Cows give us | milk |
| 123 | Hens lay | eggs |
| 124 | Fish swim in | water |
| 125 | Birds fly with their | wings |
| 126 | We smell with our | nose |
| 127 | We taste with our | tongue |
| 128 | We chew food with our | teeth |
| 129 | We walk on our two | feet |
| 130 | Each hand has five | fingers |
| 131 | The heart pumps | blood |
| 132 | We breathe with our | lungs |
| 133 | The brain is inside the | head |
| 134 | Boiling water turns into | steam |
| 135 | Ice melts into | water |
| 136 | Rain falls from the | clouds |
| 137 | The Sun rises in the | east |
| 138 | The Sun sets in the | west |
| 139 | At night the sky is full of | stars |
| 140 | The Moon goes around the | Earth |
| 141 | The closest planet to the Sun is | Mercury |
| 142 | The largest planet in the solar system is | Jupiter |
| 143 | The planet with the famous rings is | Saturn |
| 144 | The red planet is called | Mars |
| 145 | The largest continent is | Asia |
| 146 | The longest river in Africa is the | Nile |
| 147 | The highest mountain on Earth is Mount | Everest |
| 148 | The largest land animal is the | elephant |
| 149 | The tallest animal is the | giraffe |
| 150 | The fastest land animal is the | cheetah |
| 151 | The largest animal in the ocean is the blue | whale |
| 152 | The king of the jungle is the | lion |
| 153 | Bread is made from | flour |
| 154 | Wine is made from | grapes |
| 155 | Cheese is made from | milk |
| 156 | Windows are made of | glass |
| 157 | Tyres are made of | rubber |
| 158 | Butter is made from | cream |
| 159 | Raisins are dried | grapes |
| 160 | A triangle has three | sides |
| 161 | A square has four equal | sides |
| 162 | A spider has eight | legs |
| 163 | A bicycle has two | wheels |
| 164 | A clock tells the | time |
| 165 | A thermometer measures | temperature |
| 166 | You cut paper with | scissors |
| 167 | You unlock a door with a | key |
| 168 | You write on a blackboard with | chalk |
| 169 | You sweep the floor with a | broom |
| 170 | You eat soup with a | spoon |
| 171 | You sleep in a | bed |
| 172 | You read a | book |
| 173 | Doctors work in a | hospital |
| 174 | Teachers work in a | school |
| 175 | A person who bakes bread is a | baker |
| 176 | A person who flies a plane is a | pilot |
| 177 | A person who paints pictures is an | artist |
| 178 | A person who grows crops is a | farmer |
| 179 | Your mother's sister is your | aunt |
| 180 | Your father's father is your | grandfather |
| 181 | The first month of the year is | January |
| 182 | The last month of the year is | December |
| 183 | The first letter of the alphabet is | A |
| 184 | The coldest season of the year is | winter |
| 185 | The hottest season of the year is | summer |
| 186 | The chemical formula for water is | H2O |
| 187 | The gas we need to breathe is called | oxygen |
| 188 | Plants need water and | sunlight |
| 189 | The author of Hamlet is William | Shakespeare |
| 190 | The first man on the Moon was Neil | Armstrong |
| 191 | The painter of the Mona Lisa is Leonardo da | Vinci |
| 192 | The Great Wall is in | China |
| 193 | The Statue of Liberty is in New | York |
| 194 | The Eiffel Tower is in | Paris |
| 195 | The currency of Japan is the | yen |
| 196 | The currency of the United Kingdom is the | pound |
| 197 | Bananas grow on | trees |
| 198 | Penguins live near the South | Pole |
| 199 | Bees collect nectar from | flowers |
| 200 | Camels live in the | desert |
