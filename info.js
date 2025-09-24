const datetime = Date.now();
console.log(`Current timestamp: ${datetime}`);


const date = new Date();
console.log(`Current date and time: ${date.toLocaleString({} , { hour: '2-digit', minute: '2-digit' })}`);

console.log("date" , date)
console.log("date" , date.toLocaleString())


console.log(new Date().toLocaleString(undefined, { hour: '2-digit', minute: '2-digit' }))