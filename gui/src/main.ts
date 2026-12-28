import { mount } from 'svelte';
import '../../site/assets/fonts.css';
import './app.css';
import App from './App.svelte';

mount(App, { target: document.getElementById('app')! });
