import { Dog, Hash, ImageUp, Images, ListOrdered, Music, Scissors, Split, Target, Timer, Type } from "lucide-react";
import { BrandIcon } from "@/components/brand-icon";
import { PianoRoll } from "@/components/piano-roll";

export function MachineLearning() {
  return (
    <section className="section ml" id="machine-learning" data-ground="paper" aria-labelledby="ml-title">
      <div className="wrap">
        <header className="section-head">
          <h2 className="display" id="ml-title" data-split>Machine learning</h2>
          <p data-reveal>One of my hobbies is building machine learning projects, and they all live in <a className="text-link" target="_blank" rel="noopener noreferrer" href="https://github.com/FelipeMestre/MachineLearning">this repository</a>. It widens my toolkit as an engineer and gives me different angles when I solve problems. It started in college when studying statistics and ML models</p>
        </header>

        <article className="feature feature--score">
          <div data-reveal>
            <h3>A Transformer, built layer by layer</h3>
            <p className="project__lede">As music is one of my passions, i decided to combine it with machine learning and build a game that let’s you write a melody and receive
              the chords to serve as backing track for that melody. It is a transformer model made with Keras
            </p>
            <dl className="facts">
              <div><dt><Music className="icon" aria-hidden="true" />Songs in POP909 dataset</dt><dd>909</dd></div>
              <div><dt><Split className="icon" aria-hidden="true" />Train, validation, test (by song)</dt><dd>727 / 90 / 92</dd></div>
              <div><dt><Scissors className="icon" aria-hidden="true" />Training segments</dt><dd>39,111</dd></div>
              <div><dt><Timer className="icon" aria-hidden="true" />Window, every 4 seconds</dt><dd>16 s</dd></div>
              <div><dt><Hash className="icon" aria-hidden="true" />Tokens per sequence</dt><dd>1,024</dd></div>
              <div><dt><Type className="icon" aria-hidden="true" />Token vocabulary</dt><dd>391</dd></div>
            </dl>
            <a className="repo-link" target="_blank" rel="noopener noreferrer" href="https://github.com/FelipeMestre/MachineLearning/tree/main/neural-networks-from-scratch/transformer"><BrandIcon name="github" />neural-networks-from-scratch/transformer</a>
          </div>
          <figure className="roll" data-reveal>
            <p className="roll__label" id="roll-melody">Melody, what the model reads</p>
            <PianoRoll track="melody" describedBy="roll-melody" />
            <p className="roll__label" id="roll-piano">Piano, what it has to write</p>
            <PianoRoll track="piano" describedBy="roll-piano" />
            <div className="roll__axis" aria-hidden="true"><span>0 s</span><span>4</span><span>8</span><span>12</span><span>16 s</span></div>
            <figcaption>One training example: sixteen seconds of POP909 song 001, from 0:36. 39 melody notes go in and 77 piano notes come out, each placed on the 10 ms grid the tokenizer uses. Higher on the page is higher in pitch.</figcaption>
          </figure>
        </article>

        <article className="feature feature--panel">
          <div data-reveal>
            <h3>A dog breed recognizer</h3>
            <p className="project__lede">Give it a photo of a dog and it names one of 120 breeds. It is TinyViT, a compact vision transformer pretrained on ImageNet, fine-tuned end to end on Stanford Dogs and <mark className="hl">small enough to run in your browser</mark>.</p>
            <p className="project__note">It runs in your browser and nothing is uploaded. The first photo downloads the model, about 43 MB.</p>
            <dl className="facts">
              <div><dt><Dog className="icon" aria-hidden="true" />Breeds in Stanford Dogs</dt><dd>120</dd></div>
              <div><dt><Images className="icon" aria-hidden="true" />Training photos, 90 per breed</dt><dd>10,800</dd></div>
              <div><dt><Target className="icon" aria-hidden="true" />Test accuracy, 8,580 official photos</dt><dd>87.2%</dd></div>
              <div><dt><ListOrdered className="icon" aria-hidden="true" />Right breed among its five guesses</dt><dd>99.0%</dd></div>
            </dl>
            <a className="repo-link" target="_blank" rel="noopener noreferrer" href="https://github.com/FelipeMestre/MachineLearning/tree/main/computer-vision/cnn-stanford-dogs-transfer-learning"><BrandIcon name="github" />computer-vision/cnn-stanford-dogs-transfer-learning</a>
          </div>
          <div className="tryit" id="dogs-demo" data-ground="ink" data-state="idle" data-reveal>
            <div className="tryit__body">
            <h4 className="tryit__ask">Show it a dog.</h4>
            <button className="drop" type="button" id="dogs-pick">
              {/* a preview of the visitor's own photo, from a blob URL: there is nothing for next/image to optimise */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img id="dogs-preview" alt="" width="448" height="448" hidden />
              <span className="drop__idle">
                <ImageUp className="icon drop__icon" aria-hidden="true" />
                <b>Choose a dog photo</b>
                <small>or drop one here</small>
              </span>
              <span className="drop__again">Choose another photo</span>
              <span className="drop__scan" aria-hidden="true"></span>
              <span className="drop__corners" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
            </button>
            <input type="file" id="dogs-file" accept="image/*" hidden />
            <div className="tryit__read">
              <div className="ghost" aria-hidden="true">
                <p className="verdict__label">Top five guesses appear here</p>
                <p className="ghost__breed"><i></i></p>
                <ol className="meters">
                  <li><span className="ghost__name" style={{ "--w": "78%" } as React.CSSProperties}></span><b>–%</b><i></i></li>
                  <li><span className="ghost__name" style={{ "--w": "60%" } as React.CSSProperties}></span><b>–%</b><i></i></li>
                  <li><span className="ghost__name" style={{ "--w": "70%" } as React.CSSProperties}></span><b>–%</b><i></i></li>
                  <li><span className="ghost__name" style={{ "--w": "52%" } as React.CSSProperties}></span><b>–%</b><i></i></li>
                  <li><span className="ghost__name" style={{ "--w": "64%" } as React.CSSProperties}></span><b>–%</b><i></i></li>
                </ol>
              </div>
              <div className="verdict" id="dogs-out" hidden>
                <p className="verdict__label" id="dogs-label">Most likely</p>
                <p className="verdict__breed"><span id="dogs-top"></span> <b id="dogs-share"></b></p>
                <ol className="meters" id="dogs-results" aria-label="The five most likely breeds"></ol>
              </div>
              <p className="tryit__status" id="dogs-status" role="status"></p>
              <div className="tryit__bar" aria-hidden="true"><i id="dogs-bar"></i></div>
            </div>
            </div>
          </div>
        </article>
      </div>
    </section>
  );
}
